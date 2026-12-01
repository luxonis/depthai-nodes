from concurrent.futures import ThreadPoolExecutor

from depthai_nodes.logging import get_logger

logger = get_logger(__name__)
LIST_LIMIT = 1000


def complete_list(items: list, resource: str) -> list:
    if len(items) >= LIST_LIMIT:
        raise RuntimeError(
            f"Zoo {resource} reached the SDK list limit ({LIST_LIMIT}); "
            "refusing to run an incomplete model matrix."
        )
    return items


def get_models_by_platform(
    client,
    platforms: list,
    *,
    team: str,
    parser: str = "",
    release_models: list[str] | None = None,
) -> dict[str, list[str]]:
    """Select one available NN archive export per variant and platform."""
    platforms = {platform.name: platform for platform in platforms}
    models = complete_list(
        client.models.list_models(is_public=True, limit=LIST_LIMIT), "models"
    )
    models = [model for model in models if model.team_slug == team]
    allowed = (
        {slug.removeprefix(f"{team}/") for slug in release_models}
        if release_models is not None
        else None
    )

    def select(model):
        selected = {platform: [] for platform in platforms}
        if "xfeat" in model.slug:
            logger.info(
                "Excluding %s: requires a reference frame or second camera", model.slug
            )
            return selected
        variants = complete_list(
            client.variants.list_variants(
                model_id=model.id, is_public=True, limit=LIST_LIMIT
            ),
            f"variants of {model.slug}",
        )
        variants = {
            variant.id: f"{model.slug}:{variant.variant_slug}"
            for variant in variants
            if allowed is None or f"{model.slug}:{variant.variant_slug}" in allowed
            if not (
                model.slug == "convnext" and variant.variant_slug.startswith("large-")
            )
        }
        if not variants:
            return selected
        for platform in platforms:
            instances = complete_list(
                client.instances.list_instances(
                    model_id=model.id,
                    platforms=[platforms[platform]],
                    status="available",
                    is_public=True,
                    limit=LIST_LIMIT,
                ),
                f"{platform} instances of {model.slug}",
            )
            latest = {}
            for instance in sorted(instances, key=lambda item: (item.created, item.id)):
                if instance.model_version_id in variants and instance.is_nn_archive:
                    latest[variants[instance.model_version_id]] = instance
            for slug in sorted(set(variants.values()) - latest.keys()):
                logger.info(
                    "Excluding %s on %s: no available NN archive export", slug, platform
                )
            for slug, instance in sorted(latest.items()):
                if parser:
                    config = client.instances.get_config(instance.id)
                    if parser not in {head.parser for head in config.model.heads or []}:
                        continue
                # Pin the selected export so preparation cannot resolve another version.
                selected[platform].append(f"{team}/{slug}:{instance.hash}")
        return selected

    result = {platform: [] for platform in platforms}
    with ThreadPoolExecutor(max_workers=4) as executor:
        for selected in executor.map(select, models):
            for platform in platforms:
                result[platform].extend(selected[platform])
    for platform, slugs in result.items():
        slugs.sort()
        if not slugs:
            raise ValueError(f"No eligible Zoo models found for {platform}")
        logger.info("Selected %d Zoo exports for %s", len(slugs), platform)
    return result
