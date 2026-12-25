//! Threads that read files and decode chunks, as the data workers of a browser do.

use std::{
    collections::{BTreeMap, HashMap},
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    thread::{self, Scope},
};

use anyhow::{Context as _, Result, anyhow, bail};
use lens_core::{BlockRequest, Failure, Window};
use lens_data::{
    Answer, Block, Dataset, Event, Extent, Fetched, Progress, ReadError, Reader, ReaderLimits,
};
use lens_engine::{Job, JobId};

use crate::folder::Folder;

/// Memory for chunks that may be needed again, for all threads together.
const CACHE_BYTES: usize = 256 << 20;

/// What a thread is asked to do. An answer names the job.
enum Order {
    Block { job: u64, rank: u8, request: BlockRequest },
    Contrast { job: u64, channel: u32 },
    Cancel { job: u64 },
}

/// What has become of a job: an answer, or a sentence that names the file and what is wrong.
pub(crate) struct Reply {
    pub(crate) job: u64,
    pub(crate) answer: Result<Answer, String>,
}

/// The threads. They end when this is dropped.
pub(crate) struct Readers<'a> {
    folder: &'a Folder,
    orders: Vec<Sender<Order>>,
    replies: Receiver<Reply>,
    /// Which thread reads the blocks of a chunk, by [`Job::affinity`].
    owners: HashMap<u64, usize>,
}

impl<'a> Readers<'a> {
    /// Starts some threads, at least one.
    pub(crate) fn start(
        scope: &'a Scope<'a, '_>,
        folder: &'a Folder,
        dataset: &'a Dataset,
        count: usize,
    ) -> Result<Self> {
        let count = count.max(1);
        // A thread answers a fetch before it asks for the next one.
        let limits = ReaderLimits { cache_bytes: CACHE_BYTES / count, fetches: 1 };
        let (reply, replies) = mpsc::channel();
        let mut orders = Vec::new();
        for number in 0..count {
            let (order, received) = mpsc::channel();
            let reply = reply.clone();
            thread::Builder::new()
                .name(format!("reader {number}"))
                .spawn_scoped(scope, move || {
                    serve(Reader::new(dataset.clone(), limits), folder, &received, &reply);
                })
                .context("cannot start a thread")?;
            orders.push(order);
        }
        Ok(Self { folder, orders, replies, owners: HashMap::new() })
    }

    /// Objects that were asked for, and bytes that were read.
    pub(crate) fn traffic(&self) -> (u64, u64) {
        self.folder.traffic()
    }

    /// The number of threads.
    pub(crate) fn count(&self) -> usize {
        self.orders.len()
    }

    /// Asks for a block. Those of the same chunk go to the same thread, which then decodes it
    /// once, and new chunks to the threads in turn.
    pub(crate) fn read(&mut self, job: &Job) {
        let next = self.owners.len() % self.count();
        let owner = *self.owners.entry(job.affinity).or_insert(next);
        self.order(owner, Order::Block { job: job.id.0, rank: job.rank, request: job.request });
    }

    /// Withdraws a request. Its answer may be on its way already.
    pub(crate) fn cancel(&self, job: JobId) {
        for owner in 0..self.count() {
            self.order(owner, Order::Cancel { job: job.0 });
        }
    }

    fn order(&self, owner: usize, order: Order) {
        // Threads end only after this has been dropped.
        let _ = self.orders.get(owner).map(|thread| thread.send(order));
    }

    /// Waits for the next answer.
    pub(crate) fn wait(&self) -> Result<Reply> {
        self.replies.recv().context("nobody reads the files any more")
    }

    /// The answers that are there already.
    pub(crate) fn ready(&self) -> impl Iterator<Item = Reply> {
        self.replies.try_iter()
    }

    /// Reads a block while nothing else is going on.
    pub(crate) fn block(&self, request: BlockRequest) -> Result<Block> {
        self.order(0, Order::Block { job: 0, rank: 0, request });
        match self.wait()?.answer {
            Ok(Answer::Block(block)) => Ok(block),
            Ok(_) => bail!("a block has no answer"),
            Err(sentence) => Err(anyhow!(sentence)),
        }
    }

    /// Finds windows for channels while nothing else is going on. There is none for one that
    /// has no differences to show, or whose chunks are too large to look at only for this.
    pub(crate) fn windows(&self, channels: &[u32]) -> Result<Vec<Option<Window>>> {
        for (owner, &channel) in (0..self.count()).cycle().zip(channels) {
            self.order(owner, Order::Contrast { job: channel.into(), channel });
        }
        let mut found = BTreeMap::new();
        for _ in channels {
            let Reply { job, answer } = self.wait()?;
            if let Answer::Contrast(contrast) = answer.map_err(|sentence| anyhow!(sentence))? {
                found.insert(job, contrast.map(|contrast| contrast.window));
            }
        }
        Ok(channels.iter().map(|&channel| found.remove(&channel.into()).flatten()).collect())
    }
}

/// The life of a thread: it takes all orders that there are, and then does one step of the most
/// urgent work.
fn serve(mut reader: Reader, folder: &Folder, orders: &Receiver<Order>, replies: &Sender<Reply>) {
    // Why an object could not be read.
    let mut reasons = BTreeMap::new();
    let mut is_idle = true;
    loop {
        let order = match is_idle {
            true => orders.recv().map_err(TryRecvError::from),
            false => orders.try_recv(),
        };
        is_idle = false;
        let event = match order {
            Ok(Order::Block { job, rank, request }) => {
                reader.read(job, rank, request);
                continue;
            }
            Ok(Order::Contrast { job, channel }) => {
                reader.contrast(job, channel, Extent::Full);
                continue;
            }
            Ok(Order::Cancel { job }) => {
                reader.cancel(job);
                continue;
            }
            Err(TryRecvError::Disconnected) => return,
            Err(TryRecvError::Empty) => reader.poll(),
        };
        let reply = match event {
            Progress::Working | Progress::Event(Event::Abort(_)) => continue,
            Progress::Idle => {
                is_idle = true;
                continue;
            }
            Progress::Event(Event::Fetch(fetch)) => {
                let fetched = match folder.read(&fetch.path, fetch.range, fetch.limit) {
                    Ok(Some(content)) => Fetched::Bytes(content),
                    Ok(None) => Fetched::Absent,
                    Err(error) => {
                        reasons.insert(fetch.path, format!("{error:#}"));
                        Fetched::Failed(Failure::Damaged)
                    }
                };
                reader.fetched(fetch.id, fetched);
                continue;
            }
            Progress::Event(Event::Done { job, answer }) => Reply { job, answer: Ok(answer) },
            Progress::Event(Event::Failed { job, error }) => {
                let reason = match &error {
                    ReadError::Load { path, .. } => reasons.get(path).cloned(),
                    _ => None,
                };
                Reply { job, answer: Err(reason.unwrap_or_else(|| error.to_string())) }
            }
        };
        if replies.send(reply).is_err() {
            return;
        }
    }
}
