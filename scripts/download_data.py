"""Descarga Food-101 (ethz/food101 en Hugging Face) y prepara los JPEG 224x224 en una carpeta nueva."""
import argparse
from pathlib import Path
import runpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    if output == project / "data":
        parser.error("Elija otra carpeta. data conserva los metadatos de la ejecución verificada.")
    if (output / "meta.csv").exists() and not (output / "images").is_dir():
        parser.error("Hay metadatos sin imágenes. Elija una carpeta nueva para la descarga.")
    output.mkdir(parents=True, exist_ok=True)
    module = runpy.run_path(str(project / "src/prepare_data.py"))
    original_main = module["main"]
    original_main.__globals__["DATA"] = output
    original_main.__globals__["TMP"] = output / "_raw"
    original_main()
    print("Datos preparados. Compruebe identidad con companion.py preflight antes de ejecutar DINOv3.")


if __name__ == "__main__":
    main()
