"""Run the existing Ada flight benchmark with a larger vision-language model."""
from run_flight_ada import main


if __name__ == "__main__":
    main(default_model="Qwen/Qwen3-VL-32B-Instruct", default_tensor_parallel_size=2)
