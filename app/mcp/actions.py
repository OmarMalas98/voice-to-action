import asyncio
from collections import OrderedDict
from dataclasses import dataclass

from app.ws.protocol import ToolEvent


@dataclass(frozen=True)
class Outcome:
    status: str
    content: str


class Actions:
    def __init__(self, tools):
        self.tools = tools
        self.tasks: set[asyncio.Task] = set()
        self.logs: OrderedDict[str, OrderedDict[str, ToolEvent]] = OrderedDict()
        self.listeners = {}

    def attach(self, session_id, send):
        self.listeners[session_id] = send
        for event in self.logs.get(session_id, {}).values():
            send(event)

    def detach(self, session_id):
        self.listeners.pop(session_id, None)

    def publish(self, session, turn, call_id, name, status):
        event = ToolEvent(turn_id=turn, call_id=call_id, name=name, status=status)
        log = self.logs.setdefault(session, OrderedDict())
        log[call_id] = event
        log.move_to_end(call_id)
        if len(log) > 32:
            log.popitem(last=False)
        self.logs.move_to_end(session)
        if len(self.logs) > 32:
            self.logs.popitem(last=False)
        if send := self.listeners.get(session):
            send(event)

    def launch(self, session, turn, call_id, tool, args):
        self.publish(session, turn, call_id, tool.name, "running")
        task = asyncio.create_task(self._execute(session, turn, call_id, tool, args))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def _execute(self, session, turn, call_id, tool, args):
        try:
            ok, result = await tool.invoke(args)
            if ok:
                outcome = Outcome("succeeded", result)
            elif tool.policy.read_only:
                outcome = Outcome("failed", result)
            else:
                outcome = Outcome("unknown", "رجّع النظام خطأ وما تأكّدنا إذا انحفظ التغيير.")
        except asyncio.CancelledError:
            self.publish(session, turn, call_id, tool.name, "failed" if tool.policy.read_only else "unknown")
            raise
        except Exception:
            outcome = (Outcome("failed", "تعذّر الاتصال بالنظام.") if tool.policy.read_only else
                       Outcome("unknown", "ما تأكّدنا إذا انحفظ التغيير. لا تعيد الطلب تلقائياً."))
        self.publish(session, turn, call_id, tool.name, outcome.status)
        return outcome

    async def close(self):
        if self.tasks:
            await asyncio.gather(*self.tasks, return_exceptions=True)
