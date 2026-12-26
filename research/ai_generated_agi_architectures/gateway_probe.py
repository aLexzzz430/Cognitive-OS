"""Offline, no HTTP calls. Point at a trusted Cognitive-OS checkout."""
from pathlib import Path
import sys, json
from unittest.mock import Mock, patch

def experiment(checkout):
    sys.path.insert(0, str(Path(checkout).resolve()))
    try:
        import requests
    except ImportError:
        # Both clients below receive a local fixture through complete().
        import types
        sys.modules["requests"] = types.ModuleType("requests")
    from modules.llm.gateway import LLMGateway
    from modules.llm.ollama_client import OllamaClient
    from modules.llm.json_adaptor import normalize_llm_output
    cases = [("blank", ""), ("spaces", "  "), ("partial", '{"n":'),
             ("list", "[2]"), ("empty_object", "{}"), ("zero", '{"n":0}')]
    rows = []
    for label, text in cases:
        result = normalize_llm_output(text, output_kind="ollama_complete_json", expected_type="dict")
        for route in ("native", "text", "checked"):
            if route == "text":
                client = Mock(spec=["complete"])
            else:
                client = OllamaClient(model="fixture")
            client.complete = Mock(return_value=text)
            if route == "checked":
                # Design alternative for a read-only task. Retain parser status.
                def checked(prompt, **kwargs):
                    obj = normalize_llm_output(client.complete(prompt), output_kind="ollama_complete_json", expected_type="dict")
                    if not obj.ok:
                        raise ValueError(obj.error)
                    return obj.parsed_dict()
                client.complete_json = checked
            spare = Mock(spec=["complete"])
            spare.complete.return_value = '{"n":7}'
            gateway = LLMGateway(client_resolver=lambda *a: client, fallback_client_resolver=lambda *a: spare)
            with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
                value = gateway.request_json("structured_answer", "local read")
            rows.append(dict(case=label, route=route, adapter_ok=result.ok, error=result.error,
                             value=value, fallback_calls=spare.complete.call_count, primary_calls=client.complete.call_count))
    return rows

if __name__ == "__main__":
    print(json.dumps(experiment(sys.argv[1]), indent=2))
