"""Run Qwen3.5-9B in Thinking mode on the existing four flight formats."""
from run_flight_ada import main


if __name__ == "__main__":
    main(default_think_budget=1024)
