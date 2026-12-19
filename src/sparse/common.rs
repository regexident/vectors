/// Search `large[cursor..]` for `target` using exponential probes then halving.
/// Updates `cursor` to the insertion point. Returns `Some(position)` if found, `None` otherwise.
#[must_use]
pub(crate) fn galloping_seek<Idx: Ord + Copy>(
    large: &[Idx],
    cursor: &mut usize,
    target: Idx,
) -> Option<usize> {
    let length = large.len();

    if *cursor >= length {
        return None;
    }

    if *cursor + 1 >= length {
        *cursor = length;

        return None;
    }

    let (last_smaller, final_step) = {
        let mut step: usize = 1;
        let mut last_smaller = *cursor;
        loop {
            let probe = cursor.saturating_add(step);
            if probe >= length {
                break (last_smaller, length - last_smaller - 1);
            }
            // SAFETY: `probe < length` is verified by the `if probe >= length` check above,
            // and `large` has length `length`.
            if unsafe { *large.get_unchecked(probe) } >= target {
                break (last_smaller, step);
            }
            last_smaller = probe;
            step = match step.checked_shl(1) {
                Some(doubled) => doubled,
                None => break (last_smaller, length - last_smaller - 1),
            };
        }
    };

    if final_step == 0 {
        *cursor = length;

        return None;
    }

    let mut step = final_step.next_power_of_two() >> 1;
    let mut position = last_smaller;
    while step > 0 {
        let probe = position + step;
        // SAFETY: `probe < length` is checked in the same `if`.
        if probe < length && unsafe { *large.get_unchecked(probe) } < target {
            position = probe;
        }
        step >>= 1;
    }

    let insertion = position + 1;

    // SAFETY: `insertion < length` is checked in the same `if`.
    if insertion < length && unsafe { *large.get_unchecked(insertion) } == target {
        *cursor = insertion + 1;
        Some(insertion)
    } else {
        *cursor = insertion;
        None
    }
}
