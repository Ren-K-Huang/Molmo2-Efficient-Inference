"""CPU-only controller policy. Graph caps may shrink only before a plan is locked."""
MAX_GRAPHS = 7
MIN_GRAPHS = 1
INIT_RETRIES = 1
GRAPH_MEMORY_PHASES = {"graph_capture", "graph_verify", "warmup"}


def retry_decision(status, cap, plan_locked, any_cases, init_retries):
    """Return (action, next_cap). Never adapt on an accuracy/QA error."""
    if not status or status.get("status") != "FAILED" or not status.get("memory_error"):
        return "stop", cap
    phase = status.get("phase")
    if phase == "fp8_setup" and init_retries < INIT_RETRIES:
        return "retry_init", cap
    if (phase in GRAPH_MEMORY_PHASES and not plan_locked and not any_cases
            and cap > MIN_GRAPHS):
        return "shrink", cap - 1
    return "stop", cap
