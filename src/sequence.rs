use crate::{SeqId, TokenId};

/// A request's token history plus its block table.
///
/// `blocks.len() == ceil(tokens.len() / block_size)`. All blocks except
/// possibly the last are full. The trailing partial block is private to the
/// sequence and never registered in a prefix cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sequence {
    pub id: SeqId,
    pub tokens: Vec<TokenId>,
    pub blocks: Vec<crate::BlockId>,
}

impl Sequence {
    pub fn new(id: SeqId) -> Self {
        Self {
            id,
            tokens: Vec::new(),
            blocks: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn full_blocks(&self, block_size: usize) -> usize {
        self.tokens.len() / block_size
    }

    pub fn partial_len(&self, block_size: usize) -> usize {
        self.tokens.len() % block_size
    }

    pub(crate) fn blocks_needed(&self, additional: usize, block_size: usize) -> usize {
        let mut remaining = additional;
        let mut needed = 0;
        if !self.tokens.len().is_multiple_of(block_size) {
            let room = block_size - self.tokens.len() % block_size;
            let filled = room.min(remaining);
            remaining -= filled;
        }
        needed += remaining.div_ceil(block_size);
        needed
    }
}
