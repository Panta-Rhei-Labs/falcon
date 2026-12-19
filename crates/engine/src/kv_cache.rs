use crate::config::*;
pub(crate) use ultrafast_kernels::Cache;
pub(crate) fn owner(i: usize) -> usize {
    if i < KV_LAYERS {
        i
    } else if global(i) {
        23
    } else {
        22
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_kv_routes_to_last_matching_layer() {
        for i in 0..LAYERS {
            assert!(owner(i) < KV_LAYERS);
            assert_eq!(dim(owner(i)), dim(i));
            assert_eq!(
                owner(i),
                (0..=i.min(23))
                    .rev()
                    .find(|&j| global(i) == global(j))
                    .unwrap()
            );
        }
    }
}
