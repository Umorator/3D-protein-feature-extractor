"""Command-line interface for secretome3d."""

from __future__ import annotations

import argparse
import sys

from .pipeline import run_pipeline, run_survey


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="secretome3d",
        description=(
            "Filter secreted proteins from a proteome FASTA, fetch 3D "
            "structures (AlphaFold DB), and extract structural descriptors."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the full pipeline on one proteome.")
    run.add_argument("--fasta", required=True, help="Proteome FASTA (UniProt-style headers preferred).")
    run.add_argument("--out", required=True, help="Output directory.")
    run.add_argument("--label", default="proteome", help="Label for the output CSV.")
    run.add_argument("--max", dest="max_proteins", type=int, default=None,
                     help="Cap the number of secreted proteins processed (demo mode).")
    run.add_argument("--sec-only", action="store_true",
                     help="Exclude Tat-signal proteins (Sec pathway only).")

    surv = sub.add_parser(
        "survey",
        help="Compare localization classes (secreted/membrane/cytoplasmic) "
        "using UniProtKB annotations.",
    )
    surv.add_argument("--fasta", required=True, help="Proteome FASTA.")
    surv.add_argument("--annotations", required=True,
                      help="UniProt TSV export with subcellular-location "
                      "annotations (Entry, Subcellular location [CC], Keywords).")
    surv.add_argument("--out", required=True, help="Output directory.")
    surv.add_argument("--label", default="proteome", help="Label for the output CSV.")
    surv.add_argument("--per-class", type=int, default=300,
                      help="Max proteins sampled per localization class.")
    surv.add_argument("--seed", type=int, default=42, help="Sampling seed.")
    surv.add_argument("--experimental-only", action="store_true",
                      help="Keep only annotations with experimental evidence "
                      "(ECO:0000269).")

    args = parser.parse_args(argv)

    if args.command == "run":
        df = run_pipeline(
            fasta_path=args.fasta,
            out_dir=args.out,
            max_proteins=args.max_proteins,
            include_tat=not args.sec_only,
            label=args.label,
        )
        n_ok = int((df["status"] == "ok").sum()) if len(df) else 0
        print(f"Processed {len(df)} secreted hits; {n_ok} with descriptors.")
        print(f"Results: {args.out}/descriptors_{args.label}.csv")
        return 0
    if args.command == "survey":
        df = run_survey(
            fasta_path=args.fasta,
            out_dir=args.out,
            annotations_path=args.annotations,
            per_class=args.per_class,
            seed=args.seed,
            label=args.label,
            experimental_only=args.experimental_only,
        )
        n_ok = int((df["status"] == "ok").sum()) if len(df) else 0
        print(f"Processed {len(df)} sampled proteins; {n_ok} with descriptors.")
        print(f"Results: {args.out}/survey_{args.label}.csv")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
