"""Import pinned LEAF sources or publish reviewed pgvector corpora. No automatic review."""

import argparse
import json

from app.core.config import Settings
from app.db.session import create_database_engine, create_session_factory
from app.tutor.corpus import import_leaf, publish_leaf_cases, publish_resources
from app.tutor.leaf_preview import install_leaf_preview
from app.tutor.retrieval import MODEL
from fastembed import TextEmbedding


def main():
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["import-leaf", "publish-leaf", "publish-resources", "install-leaf-preview"],
    )
    parser.add_argument("--file", type=Path)
    parser.add_argument(
        "--preview-catalog",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/leaf/preview.json",
    )
    parser.add_argument("--revision")
    parser.add_argument("--sha256")
    parser.add_argument("--version")
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--resource-reviews", type=Path)
    args = parser.parse_args()
    settings = Settings()
    if settings.deployment_scope == "commercial" and args.action != "publish-resources":
        raise ValueError("LEAF is disabled for commercial deployments")
    engine = create_database_engine(settings)
    try:
        sessions = create_session_factory(engine)
        if args.action == "import-leaf":
            if not all((args.file, args.revision, args.sha256)):
                parser.error("import-leaf requires --file, --revision and --sha256")
            manifest = import_leaf(
                sessions, args.file, revision=args.revision, expected_sha256=args.sha256
            )
        else:
            if args.action != "install-leaf-preview" and not args.version:
                parser.error("publishing requires an immutable --version")
            encoder = TextEmbedding(
                model_name=MODEL,
                cache_dir=str(settings.embedding_cache_dir),
                local_files_only=not args.download_model,
            )
            if args.action == "install-leaf-preview":
                if not args.file:
                    parser.error("install-leaf-preview requires the pinned source --file")
                manifest = install_leaf_preview(
                    sessions,
                    args.file,
                    args.preview_catalog,
                    encoder=encoder,
                    deployment_scope=settings.deployment_scope,
                )
            elif args.action == "publish-leaf":
                if not args.file:
                    parser.error("publish-leaf requires a reviewed case --file")
                manifest = publish_leaf_cases(
                    sessions,
                    args.file,
                    version=args.version,
                    encoder=encoder,
                    deployment_scope=settings.deployment_scope,
                )
            else:
                manifest = publish_resources(
                    sessions,
                    version=args.version,
                    encoder=encoder,
                    review_file=args.resource_reviews,
                )
        print(json.dumps(manifest, ensure_ascii=False))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
