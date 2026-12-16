use std::num::NonZeroU32;

use crate::{Phase, SequenceStep, TokenRange};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanningConfig {
    pub max_batch_tokens: Option<NonZeroU32>,
    pub prefill_chunk_size: NonZeroU32,
    pub checkpoint_alignment: Option<NonZeroU32>,
    pub checkpoint_interval: u32,
    /// Largest prefill end that can publish aligned prefixes inline after the step without
    /// splitting. Full-context layouts pass u32::MAX, sliding-window layouts pass the unwrapped
    /// ring span, and recurrent state layouts pass None.
    pub inline_prefix_limit: Option<u32>,
    /// Decode and prefill rows may share a dispatch. The scheduler orders
    /// decode rows first, so the token budget truncates prefill.
    pub mixed_phases: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RequestProgress {
    pub phase: Phase,
    pub prefill_length: u32,
    pub logical_context: u32,
    /// Leading prompt positions whose KV cache the runner injects instead of computing.
    pub injected_prefix: u32,
    pub sample_at_prefill_end: bool,
    /// Half-open token ranges which must be processed in one prefill row.
    pub atomic_prefill_spans: Vec<(u32, u32)>,
    /// A detected common prompt boundary whose exact state should be retained.
    pub shared_prefix: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PlanningError {
    #[error("scheduler selected requests from different phases")]
    MixedPhases,
    #[error("prefill cursor must be before prompt length")]
    InvalidPrefillProgress,
    #[error("an atomic prefill span exceeds the current row token budget")]
    AtomicPrefillSpanExceedsBudget,
    #[error("scheduled token range overflows u32")]
    TokenRangeOverflow,
}

/// Choose the token range for each request in the current dispatch.
///
pub fn schedule_ready_prefix(
    requests: &[RequestProgress],
    config: PlanningConfig,
) -> Result<Vec<SequenceStep>, PlanningError> {
    let Some(first) = requests.first() else {
        return Ok(Vec::new());
    };
    if !config.mixed_phases && requests.iter().any(|request| request.phase != first.phase) {
        return Err(PlanningError::MixedPhases);
    }

    // Injected tokens skip model compute and only map KV into pages, so each step can admit up to
    // 32x the compute token budget in injected tokens while keeping computed tokens within
    // `max_batch_tokens` and `prefill_chunk_size`.
    const INJECTED_BATCH_MULTIPLIER: u32 = 32;

    let mut remaining_batch_tokens = config.max_batch_tokens.map(NonZeroU32::get);
    let mut remaining_injected_tokens = config
        .max_batch_tokens
        .map(|limit| limit.get().saturating_mul(INJECTED_BATCH_MULTIPLIER));
    let max_row_injected = config
        .prefill_chunk_size
        .get()
        .saturating_mul(INJECTED_BATCH_MULTIPLIER);
    let mut steps = Vec::with_capacity(requests.len());
    for request in requests {
        if remaining_batch_tokens == Some(0) {
            break;
        }
        let count = match request.phase {
            Phase::Prefill => {
                let remaining = request
                    .prefill_length
                    .checked_sub(request.logical_context)
                    .filter(|remaining| *remaining != 0)
                    .ok_or(PlanningError::InvalidPrefillProgress)?;
                let injected_left = request
                    .injected_prefix
                    .min(request.prefill_length)
                    .saturating_sub(request.logical_context);
                if injected_left == 0 {
                    let desired = remaining.min(config.prefill_chunk_size.get());
                    remaining_batch_tokens.map_or(desired, |budget| desired.min(budget))
                } else {
                    let injected_budget = remaining_injected_tokens.unwrap_or(u32::MAX);
                    if injected_budget == 0
                        || (!steps.is_empty() && injected_left > injected_budget)
                    {
                        break;
                    }
                    let injected_take = injected_left.min(max_row_injected).min(injected_budget);
                    let computed_take = if injected_take == injected_left {
                        let computed_left = remaining - injected_left;
                        let desired_compute = computed_left.min(config.prefill_chunk_size.get());
                        let take = remaining_batch_tokens
                            .map_or(desired_compute, |budget| desired_compute.min(budget));
                        if !steps.is_empty()
                            && computed_left <= config.prefill_chunk_size.get()
                            && take < computed_left
                        {
                            break;
                        }
                        take
                    } else {
                        0
                    };
                    injected_take
                        .checked_add(computed_take)
                        .ok_or(PlanningError::TokenRangeOverflow)?
                }
            }
            Phase::Decode => 1,
        };
        let hard_end = request
            .logical_context
            .checked_add(count)
            .ok_or(PlanningError::TokenRangeOverflow)?;
        let mut end = hard_end;
        let split_checkpoints = request.phase == Phase::Prefill
            && config
                .inline_prefix_limit
                .is_none_or(|limit| hard_end > limit);
        if split_checkpoints
            && let Some(alignment) = config.checkpoint_alignment
        {
            // A cached request must replay at least one token to recover its
            // logits. At prompt end, therefore stop at the final checkpoint
            // strictly before the input boundary. Intermediate chunks merely
            // round down to a checkpoint without forcing tiny per-block calls.
            let checkpoint_limit = if hard_end == request.prefill_length {
                hard_end.saturating_sub(1)
            } else {
                hard_end
            };
            let checkpoint_end = checkpoint_limit / alignment * alignment.get();
            if checkpoint_end > request.logical_context && checkpoint_end < hard_end {
                end = checkpoint_end;
            }
        }
        if request.phase == Phase::Prefill {
            if split_checkpoints {
                let periodic = if config.checkpoint_interval == 0 {
                    None
                } else {
                    request
                        .logical_context
                        .checked_div(config.checkpoint_interval)
                        .and_then(|block| block.checked_add(1))
                        .and_then(|block| block.checked_mul(config.checkpoint_interval))
                };
                for checkpoint in periodic.into_iter().chain([request.shared_prefix]) {
                    if request.logical_context < checkpoint
                        && checkpoint < end
                        && !request
                            .atomic_prefill_spans
                            .iter()
                            .any(|&(start, end)| start < checkpoint && checkpoint < end)
                    {
                        end = checkpoint;
                    }
                }
            }
            for &(span_start, span_end) in &request.atomic_prefill_spans {
                if span_start < end && end < span_end {
                    if span_end <= hard_end {
                        end = span_end;
                    } else if span_start > request.logical_context {
                        end = span_start;
                    } else if steps.is_empty() {
                        return Err(PlanningError::AtomicPrefillSpanExceedsBudget);
                    } else {
                        return Ok(steps);
                    }
                    break;
                }
            }
        }
        let count = NonZeroU32::new(end - request.logical_context)
            .expect("atomic spans preserve positive request work");
        steps.push(SequenceStep {
            phase: request.phase,
            tokens: TokenRange {
                start: request.logical_context,
                count,
            },
            sample: match request.phase {
                Phase::Prefill => request.sample_at_prefill_end && end == request.prefill_length,
                Phase::Decode => true,
            },
        });
        let injected_used = match request.phase {
            Phase::Prefill => end
                .min(request.injected_prefix)
                .saturating_sub(request.logical_context),
            Phase::Decode => 0,
        };
        let computed_used = count.get() - injected_used;
        if let Some(remaining) = &mut remaining_batch_tokens {
            *remaining -= computed_used;
        }
        if let Some(remaining) = &mut remaining_injected_tokens {
            *remaining -= injected_used;
        }
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefill(prefill_length: u32, logical_context: u32) -> RequestProgress {
        RequestProgress {
            phase: Phase::Prefill,
            prefill_length,
            logical_context,
            injected_prefix: 0,
            sample_at_prefill_end: true,
            atomic_prefill_spans: Vec::new(),
            shared_prefix: 0,
        }
    }

    #[test]
    fn token_budget_and_chunk_limit_compose() {
        let steps = schedule_ready_prefix(
            &[prefill(4, 0), prefill(4, 0)],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(3),
                prefill_chunk_size: NonZeroU32::new(2).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[0].tokens.count.get(), 2);
        assert_eq!(steps[1].tokens.count.get(), 1);
        assert!(!steps[0].sample);
        assert!(!steps[1].sample);
    }

    #[test]
    fn token_budget_is_consumed_in_request_order() {
        let steps = schedule_ready_prefix(
            &[prefill(4, 0), prefill(4, 0)],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(4),
                prefill_chunk_size: NonZeroU32::new(8).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].tokens.count.get(), 4);
        assert!(steps[0].sample);
    }

    #[test]
    fn prefills_are_not_limited_by_cache_page_boundaries() {
        let steps = schedule_ready_prefix(
            &[prefill(100, 30)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(50).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();
        assert_eq!(steps[0].tokens.count.get(), 50);
    }

    #[test]
    fn recurrent_prefill_stops_once_at_the_last_checkpoint_before_prompt_end() {
        let first = schedule_ready_prefix(
            &[prefill(10, 0)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();
        assert_eq!(first[0].token_end(), Some(8));
        assert!(!first[0].sample);

        let suffix = schedule_ready_prefix(
            &[prefill(10, 8)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();
        assert_eq!(suffix[0].token_end(), Some(10));
        assert!(suffix[0].sample);

        let exact = schedule_ready_prefix(
            &[prefill(8, 0)],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(32).unwrap(),
                checkpoint_alignment: NonZeroU32::new(4),
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();
        assert_eq!(exact[0].token_end(), Some(4));
        assert!(!exact[0].sample);
    }

    #[test]
    fn checkpoint_rounding_never_splits_an_atomic_prefill_span() {
        let mut request = prefill(284, 0);
        request.atomic_prefill_spans = vec![(14, 280)];
        let first = schedule_ready_prefix(
            &[request],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(4096),
                prefill_chunk_size: NonZeroU32::new(4096).unwrap(),
                checkpoint_alignment: NonZeroU32::new(64),
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();

        assert_eq!(first[0].tokens.start, 0);
        assert_eq!(first[0].token_end(), Some(280));
        assert!(!first[0].sample);
    }

    #[test]
    fn replay_prefill_does_not_sample_an_already_generated_token() {
        let steps = schedule_ready_prefix(
            &[RequestProgress {
                phase: Phase::Prefill,
                prefill_length: 6,
                logical_context: 0,
                injected_prefix: 0,
                sample_at_prefill_end: false,
                atomic_prefill_spans: Vec::new(),
                shared_prefix: 0,
            }],
            PlanningConfig {
                max_batch_tokens: None,
                prefill_chunk_size: NonZeroU32::new(8).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: false,
            },
        )
        .unwrap();
        assert_eq!(steps[0].token_end(), Some(6));
        assert!(!steps[0].sample);
    }

    #[test]
    fn phases_must_be_homogeneous() {
        let decode = RequestProgress {
            phase: Phase::Decode,
            prefill_length: 4,
            logical_context: 4,
            injected_prefix: 0,
            sample_at_prefill_end: false,
            atomic_prefill_spans: Vec::new(),
            shared_prefix: 0,
        };
        assert_eq!(
            schedule_ready_prefix(
                &[prefill(4, 0), decode],
                PlanningConfig {
                    max_batch_tokens: None,
                    prefill_chunk_size: NonZeroU32::new(4).unwrap(),
                    checkpoint_alignment: None,
                    checkpoint_interval: 0,
                    inline_prefix_limit: None,
                    mixed_phases: false,
                },
            ),
            Err(PlanningError::MixedPhases)
        );
    }

    #[test]
    fn mixed_phases_give_decode_one_token_and_prefill_the_rest_of_the_budget() {
        let decode = RequestProgress {
            phase: Phase::Decode,
            prefill_length: 4,
            logical_context: 4,
            injected_prefix: 0,
            sample_at_prefill_end: false,
            atomic_prefill_spans: Vec::new(),
            shared_prefix: 0,
        };
        let steps = schedule_ready_prefix(
            &[decode.clone(), decode, prefill(10, 0), prefill(10, 0)],
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(8),
                prefill_chunk_size: NonZeroU32::new(16).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                inline_prefix_limit: None,
                mixed_phases: true,
            },
        )
        .unwrap();
        assert_eq!(steps.len(), 3);
        assert!(steps[..2].iter().all(|step| step.phase == Phase::Decode
            && step.tokens.count.get() == 1
            && step.sample));
        assert_eq!(steps[2].phase, Phase::Prefill);
        assert_eq!(steps[2].tokens.count.get(), 6);
        assert!(!steps[2].sample);
    }

    #[test]
    fn injected_prefix_does_not_consume_compute_token_budget() {
        let mut req = prefill(13432, 0);
        req.injected_prefix = 13400;
        let batch: Vec<_> = (0..30).map(|_| req.clone()).collect();
        let steps = schedule_ready_prefix(
            &batch,
            PlanningConfig {
                max_batch_tokens: NonZeroU32::new(8192),
                prefill_chunk_size: NonZeroU32::new(8192).unwrap(),
                checkpoint_alignment: None,
                checkpoint_interval: 0,
                inline_prefix_limit: Some(u32::MAX),
                mixed_phases: true,
            },
        )
        .unwrap();
        // 8192 * 32 = 262144 injected cap -> 19 full requests (254600 injected, 608 computed) fit in one step.
        assert_eq!(steps.len(), 19);
        assert!(steps.iter().all(|s| s.tokens.count.get() == 13432 && s.sample));
    }

    #[test]
    fn oversized_injected_prefix_chunks_cleanly() {
        let mut req = prefill(3500, 0);
        req.injected_prefix = 3468;
        let config = PlanningConfig {
            max_batch_tokens: NonZeroU32::new(100),
            prefill_chunk_size: NonZeroU32::new(100).unwrap(),
            checkpoint_alignment: None,
            checkpoint_interval: 0,
            inline_prefix_limit: Some(u32::MAX),
            mixed_phases: true,
        };
        let first = schedule_ready_prefix(std::slice::from_ref(&req), config).unwrap();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].tokens.count.get(), 3200);
        assert!(!first[0].sample);

        req.logical_context = 3200;
        let second = schedule_ready_prefix(&[req], config).unwrap();
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].tokens.count.get(), 300);
        assert!(second[0].sample);
    }
}
