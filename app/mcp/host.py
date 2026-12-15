import asyncio
from contextlib import AsyncExitStack
from dataclasses import dataclass
from datetime import timedelta
import ipaddress
import json
import os
from pathlib import Path
import sys
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter, field_validator

Name = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,30}$")]


class ToolPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    read_only: bool = False
    idempotency_field: Name | None = None


class Server(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Name
    tools: dict[Name, ToolPolicy] | None = None


class Stdio(Server):
    transport: Literal["stdio"]
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)


class SSE(Server):
    transport: Literal["sse"]
    url: str

    @field_validator("url")
    @classmethod
    def only_local(cls, value):
        parsed = urlsplit(value)
        host = parsed.hostname
        if parsed.scheme not in {"http", "https"} or not host or parsed.username:
            raise ValueError("SSE requires a local HTTP(S) URL")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            local = host == "localhost" or ("." not in host and ":" not in host)
        else:
            local = (address.is_loopback or address.is_private) and not address.is_unspecified
        if not local:
            raise ValueError("SSE requires a local IP or Compose service name")
        return value


Servers = TypeAdapter(list[Annotated[Stdio | SSE, Field(discriminator="transport")]])


def compact(value):
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in {"title", "$comment", "examples", "default"}:
            continue
        if key == "description":
            result[key] = item[:85]
        elif key in {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}:
            result[key] = {name: compact(schema) for name, schema in item.items()}
        elif key in {"anyOf", "allOf", "oneOf", "prefixItems"}:
            result[key] = [compact(schema) for schema in item]
        elif key in {"items", "additionalProperties", "not", "if", "then", "else", "contains",
                     "propertyNames", "unevaluatedProperties"}:
            result[key] = compact(item)
        else:
            result[key] = item
    return result


def refuse_remote_refs(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"$ref", "$dynamicRef"} and not item.startswith("#"):
                raise ValueError("MCP tool schemas must keep references inside the schema")
            refuse_remote_refs(item)
    elif isinstance(value, list):
        for item in value:
            refuse_remote_refs(item)


@dataclass
class Tool:
    name: str
    original_name: str
    session: object
    policy: ToolPolicy
    description: str
    validator: Draft202012Validator
    model_schema: dict

    @classmethod
    def from_mcp(cls, server: str, session, info, policy: ToolPolicy):
        schema = info.inputSchema
        refuse_remote_refs(schema)
        Draft202012Validator.check_schema(schema)
        model_schema = compact(schema)
        if field := policy.idempotency_field:
            if field not in model_schema.get("properties", {}):
                raise ValueError(f"missing idempotency field for {server}__{info.name}")
            model_schema["properties"].pop(field)
            if "required" in model_schema:
                model_schema["required"] = [name for name in model_schema["required"] if name != field]
        return cls(f"{server}__{info.name}", info.name, session, policy,
                   (info.description or info.name).strip()[:150],
                   Draft202012Validator(schema), model_schema)

    def definition(self):
        return {"type": "function", "function": {
            "name": self.name, "description": self.description, "parameters": self.model_schema,
        }}

    def arguments(self, requested: dict, call_id: str):
        data = dict(requested)
        if field := self.policy.idempotency_field:
            if field in data:
                raise ValueError("reserved tool argument")
            data[field] = call_id
        self.validator.validate(data)
        return data

    async def invoke(self, args: dict):
        async with asyncio.timeout(25):
            result = await self.session.call_tool(
                self.original_name, args, read_timeout_seconds=timedelta(seconds=24),
            )
        if result.isError:
            return False, "رفض النظام الطلب."
        content = result.structuredContent
        if content is None:
            blocks = [item.text for item in result.content if item.type == "text"]
            if len(blocks) == 1:
                try:
                    content = json.loads(blocks[0])
                except json.JSONDecodeError:
                    content = blocks[0]
            else:
                content = blocks
        return True, json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def http_client(headers=None, timeout=None, auth=None):
    return httpx.AsyncClient(headers=headers, timeout=timeout, auth=auth, trust_env=False,
                             follow_redirects=False)


class MCPHost:
    def __init__(self, path: Path):
        self.path = path
        self.tools: dict[str, Tool] = {}
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None

    async def start(self):
        ready = asyncio.get_running_loop().create_future()
        self.task = asyncio.create_task(self._serve(ready))
        try:
            await ready
        except BaseException:
            await self.close()
            raise

    async def _serve(self, ready):
        # AICODE-NOTE: AnyIO transport scopes must open and close in the same task.
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.sse import sse_client
            from mcp.client.stdio import stdio_client

            async with AsyncExitStack() as stack:
                servers = Servers.validate_json(self.path.read_text(encoding="utf-8"))
                names = set()
                for spec in servers:
                    if spec.name in names:
                        raise ValueError(f"duplicate MCP server name: {spec.name}")
                    names.add(spec.name)
                    if isinstance(spec, Stdio):
                        env = {key: os.environ[key] for key in ("SYSTEMROOT", "PATH", "PYTHONPATH")
                               if key in os.environ}
                        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
                        env.update(spec.env)
                        command = sys.executable if spec.command == "{python}" else spec.command
                        pipes = stdio_client(StdioServerParameters(command=command, args=spec.args, env=env))
                    else:
                        pipes = sse_client(spec.url, timeout=5, httpx_client_factory=http_client)
                    source, sink = await stack.enter_async_context(pipes)
                    session = await stack.enter_async_context(ClientSession(
                        source, sink, read_timeout_seconds=timedelta(seconds=8),
                    ))
                    await session.initialize()
                    await self._discover(spec, session)
                ready.set_result(None)
                await self.stop.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
            elif not self.stop.is_set():
                raise

    async def _discover(self, spec, session):
        seen = set()
        cursor = None
        for _ in range(20):
            response = await session.list_tools(cursor=cursor)
            for info in response.tools:
                if info.name in seen:
                    raise ValueError(f"duplicate tool from {spec.name}: {info.name}")
                seen.add(info.name)
                if spec.tools is not None and info.name not in spec.tools:
                    continue
                TypeAdapter(Name).validate_python(info.name)
                policy = spec.tools[info.name] if spec.tools is not None else ToolPolicy()
                tool = Tool.from_mcp(spec.name, session, info, policy)
                self.tools[tool.name] = tool
            if not response.nextCursor:
                if spec.tools is not None and set(spec.tools) - seen:
                    raise ValueError(f"configured MCP tools missing from {spec.name}")
                return
            cursor = response.nextCursor
        raise ValueError(f"too many MCP tool catalog pages from {spec.name}")

    async def close(self):
        self.stop.set()
        if self.task:
            try:
                await asyncio.wait_for(asyncio.shield(self.task), timeout=5)
            except TimeoutError:
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)
            finally:
                self.task = None
