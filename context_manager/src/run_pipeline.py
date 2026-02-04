from src.utils import load_config, read_text
from src.context_builder import ContextManager
from src.visualizer import visualize_context


def main():
    cfg = load_config("configs/context_config.yaml")
    dialogue = read_text(cfg["data_path"]).split("\n")

    cm = ContextManager(
        max_tokens=cfg["max_context_tokens"],
        summary_trigger_tokens=cfg["summary_trigger_tokens"],
        summary_max_tokens=cfg["summary_max_tokens"],
        sliding_window_overlap=cfg["sliding_window_overlap"],
        compression_ratio=cfg["compression_ratio"],
        model_name=cfg["model_name"],
        summary_model_name=cfg["summary_model_name"],
    )

    for turn in dialogue:
        cm.add_turn(turn)

    print(cm.get_context())
    visualize_context(cm.context, cfg["output_path"])


if __name__ == "__main__":
    main()
