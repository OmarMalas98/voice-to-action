import asyncio
import json

import pytest
from openpyxl import Workbook

from app.mcp.host import MCPHost
from app.mcp.actions import Outcome
from app.services.llm import Call, Ollama
from app.config import Settings
from app.ws.voice_session import workbook_listing, workbook_matches, workbook_preview
from mcp_servers import excel_server


@pytest.fixture
def workbook(tmp_path, monkeypatch):
    monkeypatch.setattr(excel_server, "ROOT", tmp_path)
    path = tmp_path / "مبيعات.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "العملاء"
    sheet.append(["العميل", "الرصيد"])
    sheet.append(["مكتبة القلعة", 2750])
    sheet.append(["مخبز النور", "=200+300"])
    book.create_sheet("داخلية").sheet_state = "hidden"
    book.save(path)
    book.close()
    return path


def test_excel_reads_rows_without_modifying_workbook(workbook):
    before = workbook.read_bytes()
    assert excel_server.list_workbooks()["workbooks"] == [workbook.name]
    assert excel_server.list_sheets(workbook.name) == {"sheets": ["العملاء", "داخلية"]}
    assert excel_server.search_rows(workbook.name, "العملاء", "القلعة") == {
        "first_row": ["العميل", "الرصيد"],
        "rows": [{"row": 2, "values": ["مكتبة القلعة", 2750]}],
    }
    assert excel_server.read_rows(workbook.name, "العملاء", 3, 1) == {
        "rows": [{"row": 3, "values": ["مخبز النور"]}],
    }
    with pytest.raises(ValueError):
        excel_server.list_sheets('../' + workbook.name)
    assert workbook.read_bytes() == before


def test_workbook_preview_resolves_spoken_short_name(workbook):
    preview = excel_server.preview_workbook("المبيعات")
    assert preview["workbook"] == workbook.name
    assert preview["sheets"][0]["populated_rows"] == 3
    rendered = workbook_preview(Outcome("succeeded", json.dumps(preview)), "المبيعات")
    assert "العملاء" in rendered and "2750" in rendered
    assert excel_server.preview_workbook("المخزون") == {"choices": []}

    async def run():
        llm = Ollama(Settings())
        try:
            tool = {"function": {"name": "excel__preview_workbook"}}
            for phrase, name in (("عطيني ملخص ملف المخزون", "المخزون"), ("طيب ملف المبيعات شو فيه؟", "المبيعات")):
                assert await llm.route([], phrase, [], [tool], lambda: None, "native") == [
                    Call("excel__preview_workbook", {"workbook": name}),
                ]
        finally:
            await llm.close()

    asyncio.run(run())


def test_excel_stdio_lookup(workbook, tmp_path):
    async def run():
        config = tmp_path / "mcp.json"
        config.write_text(json.dumps([{
            "name": "excel", "transport": "stdio", "command": "{python}",
            "args": ["-m", "mcp_servers.excel_server"],
            "env": {"EXCEL_DIR": str(workbook.parent)},
            "tools": {"search_rows": {"read_only": True}},
        }]), encoding="utf-8")
        host = MCPHost(config)
        await host.start()
        try:
            tool = host.tools["excel__search_rows"]
            assert tool.policy.read_only
            args = tool.arguments({"workbook": workbook.name, "sheet": "العملاء", "query": "القلعة"}, "fixture")
            ok, result = await tool.invoke(args)
            assert ok and json.loads(result)["rows"][0]["values"] == ["مكتبة القلعة", 2750]
        finally:
            await host.close()

    asyncio.run(run())


def test_spoken_workbook_list_uses_actual_directory_result():
    async def run():
        llm = Ollama(Settings())
        try:
            tool = {"function": {"name": "excel__list_workbooks"}}
            calls = await llm.route([], "شو عندك ملفات اكسل؟", [], [tool], lambda: None, "native")
            assert calls == [Call("excel__list_workbooks", {})]
        finally:
            await llm.close()

    asyncio.run(run())
    reply = workbook_listing(Outcome("succeeded", '{"workbooks":["المخزون.xlsx","مبيعات.xlsx"],"next_offset":null}'))
    assert "المخزون.xlsx" in reply and "مبيعات.xlsx" in reply
    assert "فارغ" in workbook_listing(Outcome("succeeded", '{"workbooks":[]}'))
    assert "تعذّر" in workbook_listing(Outcome("failed", ""))
    row = Outcome("succeeded", '{"first_row":["العميل","الرصيد"],"rows":[{"row":2,"values":["مكتبة القلعة",275000]}]}')
    reply = workbook_matches(row, "مبيعات.xlsx", "العملاء")
    assert "العملاء" in reply and "الرصيد 275000" in reply
