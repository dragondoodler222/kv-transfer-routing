# Prompt-length buckets and micro-batch packing for training.
# Prompts are grouped by token length (`short` <= 4k, `med` <= 16k, `long` > 16k) for
# length-stratified batching and per-length held-out KL reporting. `pack_into_parts` sorts a
# training batch by length and splits it into micro-batches for gradient accumulation so short
# prompts are not padded out to the longest prompt in the batch.

from collections.abc import Callable, Sequence

SHORT_BUCKET_MAX = 4_096
MEDIUM_BUCKET_MAX = 16_384

LENGTH_BUCKETS: tuple[tuple[str, int | None], ...] = (
    ("short", SHORT_BUCKET_MAX),
    ("med", MEDIUM_BUCKET_MAX),
    ("long", None),
)
BUCKET_NAMES: tuple[str, ...] = tuple(name for name, _ in LENGTH_BUCKETS)


def length_bucket(length: int) -> str:
    for name, upper in LENGTH_BUCKETS:
        if upper is None or length <= upper:
            return name
    return LENGTH_BUCKETS[-1][0]


# Sorts items by length to minimize padding, then greedily packs them into gradient-accumulation
# parts while each part stays within `max_items` and `fits(candidate)`.
def pack_into_parts[T](
    batch: Sequence[T],
    length: Callable[[T], int],
    fits: Callable[[Sequence[T]], bool],
    max_items: int,
) -> list[list[T]]:
    parts: list[list[T]] = []
    for item in sorted(batch, key=length):
        if parts and len(parts[-1]) < max_items and fits([*parts[-1], item]):
            parts[-1].append(item)
        else:
            parts.append([item])
    return parts


# Budget predicate for `pack_into_parts`: padded token count stays within `max_tokens`, and items
# longer than `single_above` always run alone. Assumes `pack_into_parts` sorts ascending by length.
def padded_token_budget[T](
    length: Callable[[T], int],
    max_tokens: int,
    *,
    single_above: int | None = None,
) -> Callable[[Sequence[T]], bool]:
    def fits(candidate: Sequence[T]) -> bool:
        longest = length(candidate[-1])
        if single_above is not None and longest > single_above:
            return False
        return len(candidate) * longest <= max_tokens

    return fits
