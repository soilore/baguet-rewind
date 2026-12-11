"""Git-native CLI for baguet-rewind."""

from __future__ import annotations

import argparse
import getpass
import json
import sys
from typing import Sequence

from . import __version__
from .bench import run_benchmark
from .catalog import OFFICIAL_CATALOG, list_official_deltas, pull_official_delta, resolve_delta_pack
from .errors import BaguetRewindError
from .repo import RewindRepository, apply_delta_bundle, pack_checkpoint_delta, restore_model_bundle, verify_delta_bundle


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baguet-rewind",
        description="Git-native lossless differential checkpoints and time-travel for LLM fine-tuning and LoRA.",
    )
    parser.add_argument("--version", action="version", version=f"baguet-rewind {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize a .rewind repository bound to a base checkpoint")
    p_init.add_argument("base", help="Path to base .safetensors or .npz checkpoint")
    p_init.add_argument("--dir", dest="repo_dir", default=".", help="Repository directory (default: .)")
    p_init.add_argument("--force", action="store_true", help="Re-initialize an existing repository")

    p_commit = sub.add_parser("commit", help="Commit a fine-tuned checkpoint as a differential delta")
    p_commit.add_argument("checkpoint", help="Path to fine-tuned .safetensors or .npz checkpoint")
    p_commit.add_argument("-m", "--message", default="", help="Revision commit message")
    p_commit.add_argument("--step", type=int, default=None, help="Training step number")
    p_commit.add_argument("--dir", dest="repo_dir", default=".", help="Repository directory (default: .)")
    p_commit.add_argument("--encrypt", action="store_true", help="Enable optional BGT-AE encryption (Growth+ tier)")
    p_commit.add_argument("--passphrase", default=None, help="Passphrase (>=12 chars) when --encrypt is set")
    p_commit.add_argument("--license-key", default=None, help="Optional BGTL1 license key")

    p_log = sub.add_parser("log", help="Show differential revision history")
    p_log.add_argument("--dir", dest="repo_dir", default=".", help="Repository directory (default: .)")
    p_log.add_argument("--json", dest="as_json", action="store_true", help="Output JSON")

    p_diff = sub.add_parser("diff", help="Zero-unpack diff between two revisions")
    p_diff.add_argument("rev_a", help="First revision ID (e.g. rev-0001)")
    p_diff.add_argument("rev_b", help="Second revision ID (e.g. rev-0002)")
    p_diff.add_argument("--dir", dest="repo_dir", default=".", help="Repository directory (default: .)")

    p_co = sub.add_parser("checkout", help="Restore a revision bit-exact against the base checkpoint")
    p_co.add_argument("rev_id", help="Revision ID to restore (e.g. rev-0001)")
    p_co.add_argument("output", help="Output .safetensors or .npz path")
    p_co.add_argument("--dir", dest="repo_dir", default=".", help="Repository directory (default: .)")
    p_co.add_argument("--base", default=None, help="Optional override path to base checkpoint")
    p_co.add_argument("--passphrase", default=None, help="Passphrase for encrypted revisions")
    p_co.add_argument("--license-key", default=None, help="Optional BGTL1 license key")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 bit-exact reconstruction and BGTR-AUDIT-1.0 receipt")
    p_ver.add_argument("rev_id", help="Revision ID to verify")
    p_ver.add_argument("--dir", dest="repo_dir", default=".", help="Repository directory (default: .)")
    p_ver.add_argument("--base", default=None, help="Optional override path to base checkpoint")
    p_ver.add_argument("--passphrase", default=None, help="Passphrase for encrypted revisions")
    p_ver.add_argument("--license-key", default=None, help="Optional BGTL1 license key")

    p_list = sub.add_parser("list", help="List curated free 2026 official differential model deltas")
    p_list.add_argument("--dir", dest="dest_dir", default=None, help="Custom delta cache directory")
    p_list.add_argument("--json", dest="as_json", action="store_true", help="Output JSON")

    p_pull = sub.add_parser("pull", help="Download and verify a free official differential delta pack")
    p_pull.add_argument("name", choices=sorted(OFFICIAL_CATALOG.keys()))
    p_pull.add_argument("--dir", dest="dest_dir", default=None, help="Target delta cache directory")

    p_vpack = sub.add_parser("verify-pack", help="Verify a .bgtv vault or local delta directory + BGTR-AUDIT-1.0 receipt")
    p_vpack.add_argument("pack", help="Official delta pack name, .bgtv file, or local bundle directory")
    p_vpack.add_argument("--base", default=None, help="Optional base .safetensors path for full bit-exact roundtrip")
    p_vpack.add_argument("--dir", dest="dest_dir", default=None, help="Custom delta cache directory")
    p_vpack.add_argument("--no-official", action="store_true", help="Skip official signature check for local bundles")
    p_vpack.add_argument("--license-key", default=None, help="Optional BGTL1 license key for private >64 MiB vaults")

    p_apply = sub.add_parser("apply", help="Apply a verified .bgtv vault or delta directory onto a base .safetensors bit-exact")
    p_apply.add_argument("pack", help="Official delta pack name, .bgtv file, or local bundle directory")
    p_apply.add_argument("base", help="Path to base .safetensors checkpoint")
    p_apply.add_argument("output", help="Output .safetensors path")
    p_apply.add_argument("--dir", dest="dest_dir", default=None, help="Custom delta cache directory")
    p_apply.add_argument("--no-official", action="store_true", help="Skip official signature check for local bundles")
    p_apply.add_argument("--license-key", default=None, help="Optional BGTL1 license key for private >64 MiB vaults")

    p_restore = sub.add_parser("restore", help="Reconstruct a 100% complete bit-exact SafeTensors model directory from a delta pack + base model dir")
    p_restore.add_argument("pack", help="Official delta pack name, .bgtv file, or local bundle directory")
    p_restore.add_argument("base_dir", help="Path to base SafeTensors model directory")
    p_restore.add_argument("output_dir", help="Output directory for reconstructed full model")
    p_restore.add_argument("--dir", dest="dest_dir", default=None, help="Custom delta cache directory")
    p_restore.add_argument("--no-official", action="store_true", help="Skip official signature check for local bundles")
    p_restore.add_argument("--link-identical", action="store_true", help="Hardlink identical shards instead of copying")
    p_restore.add_argument("--license-key", default=None, help="Optional BGTL1 license key for private vaults")

    p_pack = sub.add_parser("pack", help="Compress a fine-tuned checkpoint against a base model into one .bgtv vault")
    p_pack.add_argument("base", help="Path to base .safetensors or .npz checkpoint")
    p_pack.add_argument("checkpoint", help="Path to fine-tuned .safetensors or .npz checkpoint")
    p_pack.add_argument("output", help="Output .bgtv vault path")
    p_pack.add_argument("-m", "--message", default="", help="Optional revision description")
    p_pack.add_argument("--step", type=int, default=None, help="Optional training step number")
    p_pack.add_argument("--license-key", default=None, help="Optional BGTL1 license key")

    p_export = sub.add_parser("export", help="Export a .rewind revision as a single portable .bgtv vault")
    p_export.add_argument("rev_id", help="Revision ID to export (e.g. rev-0001)")
    p_export.add_argument("output", help="Output .bgtv vault path")
    p_export.add_argument("--dir", dest="repo_dir", default=".", help="Repository directory (default: .)")
    p_export.add_argument("--license-key", default=None, help="Optional BGTL1 license key")

    sub.add_parser("bench", help="Run lossless differential checkpoint benchmarks")

    p_gguf = sub.add_parser("to-gguf", help="Convert a restored model directory to GGUF via llama.cpp")
    p_gguf.add_argument("model_dir", help="Restored Hugging Face / SafeTensors model directory")
    p_gguf.add_argument("output", help="Output .gguf file path")
    p_gguf.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"])
    p_gguf.add_argument("--converter", default=None, help="Path to convert_hf_to_gguf.py")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.cmd == "init":
            repo = RewindRepository(args.repo_dir)
            cfg = repo.init(args.base, force=bool(args.force))
            print(json.dumps({"ok": True, **cfg}, indent=2))
            return 0

        if args.cmd == "commit":
            passphrase = args.passphrase
            if args.encrypt and not passphrase:
                passphrase = getpass.getpass("Passphrase (>=12 chars): ")
            if args.encrypt:
                print(
                    "[notice] --encrypt enables optional BGT-AE authenticated encryption (Growth/Enterprise tier).",
                    file=sys.stderr,
                )
            repo = RewindRepository(args.repo_dir)
            rec = repo.commit(
                args.checkpoint,
                message=args.message,
                step=args.step,
                encrypt=bool(args.encrypt),
                passphrase=passphrase,
                license_key=args.license_key,
            )
            print(json.dumps({"ok": True, **rec.to_dict()}, indent=2))
            return 0

        if args.cmd == "log":
            repo = RewindRepository(args.repo_dir)
            items = [r.to_dict() for r in repo.log()]
            if args.as_json:
                print(json.dumps({"revisions": items}, indent=2))
            elif not items:
                print("No revisions committed yet.")
            else:
                for r in items:
                    step_lbl = f"step={r['step']}" if r["step"] is not None else "step=-"
                    print(
                        f"{r['rev_id']} | {step_lbl} | {r['raw_bytes']:,} B -> {r['delta_bytes']:,} B "
                        f"(-{r['reduction_pct']:.2f}%) | dedup={r['unchanged_count']}/{r['unchanged_count'] + r['changed_count']} | {r['message']}"
                    )
            return 0

        if args.cmd == "diff":
            repo = RewindRepository(args.repo_dir)
            print(json.dumps(repo.diff(args.rev_a, args.rev_b), indent=2))
            return 0

        if args.cmd == "checkout":
            repo = RewindRepository(args.repo_dir)
            out = repo.checkout(
                args.rev_id,
                args.output,
                base_path=args.base,
                passphrase=args.passphrase,
                license_key=args.license_key,
            )
            print(json.dumps({"ok": True, "rev_id": args.rev_id, "output": str(out)}, indent=2))
            return 0

        if args.cmd == "verify":
            repo = RewindRepository(args.repo_dir)
            print(
                json.dumps(
                    repo.verify(
                        args.rev_id,
                        base_path=args.base,
                        passphrase=args.passphrase,
                        license_key=args.license_key,
                    ),
                    indent=2,
                )
            )
            return 0

        if args.cmd == "list":
            items = list_official_deltas(dest_dir=args.dest_dir)
            if args.as_json:
                print(json.dumps({"deltas": items}, indent=2))
            else:
                for item in items:
                    status = "installed" if item["installed"] else "available"
                    print(
                        f"{item['name']} | {item['dtype']} | -{item['reduction_pct']:.2f}% | "
                        f"{item['delta_bytes']:,} B | [{status}] | {item['target_model']}"
                    )
            return 0

        if args.cmd == "pull":
            out_path = pull_official_delta(args.name, dest_dir=args.dest_dir)
            print(json.dumps({"ok": True, "name": args.name, "delta_file": str(out_path), "delta_dir": str(out_path.parent)}, indent=2))
            return 0

        if args.cmd == "verify-pack":
            pack_path = resolve_delta_pack(args.pack, dest_dir=args.dest_dir)
            res = verify_delta_bundle(
                pack_path,
                base_path=args.base,
                verify_official=not bool(args.no_official),
                license_key=args.license_key,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "apply":
            pack_path = resolve_delta_pack(args.pack, dest_dir=args.dest_dir)
            out = apply_delta_bundle(
                pack_path,
                args.base,
                args.output,
                verify_official=not bool(args.no_official),
                license_key=args.license_key,
            )
            print(json.dumps({"ok": True, "output": str(out)}, indent=2))
            return 0

        if args.cmd == "restore":
            pack_path = resolve_delta_pack(args.pack, dest_dir=args.dest_dir)
            res = restore_model_bundle(
                pack_path,
                args.base_dir,
                args.output_dir,
                verify_official=not bool(args.no_official),
                link_identical=bool(args.link_identical),
                license_key=args.license_key,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "pack":
            res = pack_checkpoint_delta(
                args.base,
                args.checkpoint,
                args.output,
                message=args.message,
                step=args.step,
                license_key=args.license_key,
            )
            print(json.dumps(res, indent=2))
            return 0

        if args.cmd == "export":
            repo = RewindRepository(args.repo_dir)
            out = repo.export_pack(args.rev_id, args.output, license_key=args.license_key)
            print(json.dumps({"ok": True, "rev_id": args.rev_id, "output": str(out)}, indent=2))
            return 0

        if args.cmd == "bench":
            print(json.dumps(run_benchmark(), indent=2))
            return 0

        if args.cmd == "to-gguf":
            from .gguf_bridge import export_to_gguf

            out = export_to_gguf(
                args.model_dir,
                args.output,
                outtype=args.outtype,
                converter_script=args.converter,
            )
            print(json.dumps({"ok": True, "output": str(out), "outtype": args.outtype}, indent=2))
            return 0
    except BaguetRewindError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
