"""ReCITE-EC command-line interface."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile


def setup(path, dest):
    manifest = json.loads(Path(__file__).with_name("assets.json").read_text(encoding="utf8"))
    archives = [path] if path.is_file() else [path / k for k in manifest if (path / k).is_file()]
    if not archives:
        raise ValueError("Supply the model ZIP or its containing directory.")
    for file in archives:
        if file.name not in manifest:
            raise ValueError(f"Unrecognized model archive: {file.name}")
        with file.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != manifest[file.name]["sha256"]:
                raise ValueError(f"SHA-256 mismatch: {file.name}")
    for file in archives:
        with zipfile.ZipFile(file) as z:
            for obj in z.infolist():
                out = dest / obj.filename
                if not out.resolve().is_relative_to(dest.resolve()) or obj.is_dir():
                    raise ValueError("Unexpected archive member")
                if out.exists():
                    with out.open("rb") as f, z.open(obj) as g:
                        if (
                            hashlib.file_digest(f, "sha256").digest()
                            != hashlib.file_digest(g, "sha256").digest()
                        ):
                            raise FileExistsError(
                                f"Refusing to overwrite {out}. Use a clean destination."
                            )
                    continue
                out.parent.mkdir(exist_ok=True, parents=True)
                with z.open(obj) as g, out.open("xb") as f:
                    shutil.copyfileobj(g, f)
        print(f"Installed {file.name} in {dest}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="recite-ec", description="Rank EC3 classes from reaction SMILES."
    )
    commands = parser.add_subparsers(dest="cmd", required=True)
    s = commands.add_parser("setup", help="Install the checksum-verified model archive")
    s.add_argument("archives", type=Path)
    s.add_argument("--data", type=Path, default=Path("data"))
    p = commands.add_parser("predict", help="Single reaction or a CSV with a smiles column")
    either = p.add_mutually_exclusive_group(required=True)
    either.add_argument("--reaction")
    either.add_argument("--input", type=Path)
    p.add_argument("--model", type=Path, default=Path("data/models/integrated"))
    p.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    p.add_argument("--output", type=Path, help="JSON for one reaction, CSV for batch")
    t = commands.add_parser("fit", help="Build a new model from your own smiles,ec CSV")
    t.add_argument("csv", type=Path)
    t.add_argument("--model", type=Path, required=True)
    t.add_argument("--exhaustive", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "setup":
            setup(args.archives, args.data)
            return 0
        if args.cmd == "fit":
            from .train import fit

            print(fit(args.csv, args.model, exhaustive=args.exhaustive))
            return 0
        from .model import Predictor

        model = Predictor(args.model)
        if args.output:
            if args.output.exists():
                raise FileExistsError(f"Output already exists: {args.output}")
            args.output.parent.mkdir(exist_ok=True, parents=True)
        if args.reaction is not None:
            result = model.predict(args.reaction, args.top_k)
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
            if args.output:
                args.output.write_text(payload + "\n", encoding="utf-8")
            else:
                print(payload)
            return 0
        if not args.output:
            parser.error("--input requires --output")
        fields = [
            "row_id",
            "id",
            "status",
            "rank",
            "ec3",
            "support_label",
            "support",
            "adjustment",
            "score",
            "reference_row",
            "reference_smiles",
            "sources",
        ]
        with args.input.open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            if not rows.fieldnames or "smiles" not in rows.fieldnames:
                raise ValueError("Missing smiles column")
            failed = 0
            with args.output.open("x", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for i, row in enumerate(rows):
                    base = dict(row_id=i, id=row.get("id", i))
                    try:
                        predictions = model.predict(row["smiles"] or "", args.top_k)
                    except (ValueError, RuntimeError, OverflowError) as exc:
                        writer.writerow(dict(base, status=type(exc).__name__))
                        failed += 1
                        continue
                    if not predictions:
                        writer.writerow(dict(base, status="empty"))
                        failed += 1
                    for hit in predictions:
                        writer.writerow(dict(base, status="ok", **hit))
        print(f"Wrote {args.output}. Rows without predictions: {failed}", file=sys.stderr)
        return 0 if not failed else 2
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
