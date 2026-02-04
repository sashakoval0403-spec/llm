import json
from pathlib import Path

def visualize_context(context_list, path="outputs/context_debug.json"):
    """
    Saves current context slices and lengths for inspection.
    """
    output = [
        {"turn_id": i, "content": c, "length": len(c.split())}
        for i, c in enumerate(context_list)
    ]
    Path(path).parent.mkdir(exist_ok=True, parents=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
