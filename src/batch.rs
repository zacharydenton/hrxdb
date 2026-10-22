//! Tiled batch queries with bounded device score storage and running top-k.
use super::*;

const TILE_ROWS: usize = 262_144;

// Keep at most 64 MiB of scores, even as the reserved query width grows.
// Using the reserved width also keeps smaller subsequent batches within the
// existing allocation, without resizing or invalidating their cached plans.
fn batch_tile_rows(rows: usize, width: usize) -> usize {
    rows.min(TILE_ROWS * 64 / width.max(64))
}

/// Candidates each query keeps for a tile after the first. After the first tile
/// a query expects about k survivors a tile, so this is overflowed only when
/// its bound is weak.
const PRUNED: usize = 4_096;

fn selection_plan_width(queries: usize, k: usize) -> usize {
    // Small-k kernels are shared by all query counts within a scan width.
    // Dispatch only the real query prefix of this compiled grid.
    if k > 32 {
        queries
    } else {
        queries.next_power_of_two().max(8)
    }
}

pub(crate) struct BatchScratch {
    width: usize,
    k: usize,
    tile_rows: usize,
    query: HostBuffer,
    packed_query: Option<Buffer>,
    readback: HostBuffer,
    scores: Buffer,
    candidates: [(Buffer, Buffer); 2],
    pub(crate) running: (Buffer, Buffer),
    // Scores above each query's running k-th, at most PRUNED per query.
    // Overflow uses the existing selection scratch for parallel reduction.
    pruned: (Buffer, Buffer),
    pruned_counts: Buffer,
    plans: Vec<BatchPlan>,
    // Only the most recent exact query count, effective k, and mask mode.
    search_graph: Option<(usize, usize, bool, hrx::GraphExec)>,
    #[cfg(test)]
    immediate: bool,
    #[cfg(test)]
    padded_selection: bool,
    #[cfg(test)]
    separate_compact: bool,
}

struct BatchPlan {
    width: usize,
    scan: Kernel,
    query_pack: Option<Kernel>,
    scan_pruned: Kernel,
    selections: std::collections::HashMap<usize, crate::selection::SelectionPlan>,
    #[cfg(test)]
    compact: Kernel,
    overflow_reduce: Kernel,
    candidate_merge: Kernel,
}

impl BatchScratch {
    fn new(
        stream: &Stream,
        width: usize,
        k: usize,
        tile_rows: usize,
        padded: usize,
    ) -> Result<Self> {
        let pair = |bytes| -> Result<_> { Ok((stream.allocate(bytes)?, stream.allocate(bytes)?)) };
        let scratch = width * tile_rows.div_ceil(1024) * k * 4;
        Ok(Self {
            width,
            k,
            tile_rows,
            query: HostBuffer::new(stream, width * padded * 4)?,
            packed_query: (width >= 128)
                .then(|| stream.allocate(width * padded * 2))
                .transpose()?,
            readback: HostBuffer::new(stream, width * k * 8)?,
            scores: stream.allocate(width * tile_rows * 4)?,
            candidates: [pair(scratch)?, pair(scratch)?],
            running: pair(width * k * 4)?,
            pruned: pair(width * PRUNED * 4)?,
            pruned_counts: stream.allocate_zeroed(MAX_BATCH * 4)?,
            plans: Vec::new(),
            search_graph: None,
            #[cfg(test)]
            immediate: false,
            #[cfg(test)]
            padded_selection: false,
            #[cfg(test)]
            separate_compact: false,
        })
    }

    /// Resize tile storage for a corpus whose capacity range ends at `rows`,
    /// keeping compiled plans. Scratch of any tile size serves any corpus, so
    /// failure leaves it valid.
    pub(crate) fn retile(&mut self, stream: &Stream, rows: usize, padded: usize) -> Result<()> {
        // set_corpus also calls this when capacity is unchanged. Recorded
        // bindings and tile counts still belong to the previous snapshot.
        self.search_graph = None;
        let tile_rows = batch_tile_rows(rows, self.width);
        if tile_rows == self.tile_rows {
            return Ok(());
        }
        let mut fresh = Self::new(stream, self.width, self.k, tile_rows, padded)?;
        fresh.plans = std::mem::take(&mut self.plans);
        *self = fresh;
        Ok(())
    }

    pub(crate) fn abandon(&mut self) {
        self.query.abandon();
        self.readback.abandon();
    }
}

fn batch_size(dimensions: usize, values: usize, k: usize) -> Result<usize> {
    if !(1..=MAX_K).contains(&k) {
        return Err(invalid("k must be in 1..=1024"));
    }
    if !values.is_multiple_of(dimensions) {
        return Err(invalid(
            "batch queries must contain complete dimension-sized rows",
        ));
    }
    let count = values / dimensions;
    if count > MAX_BATCH {
        return Err(invalid(
            "a query batch supports at most 256 rows; split larger batches",
        ));
    }
    Ok(count)
}

impl Searcher {
    /// Bytes reserved in batch query, score, selection, and readback buffers.
    ///
    /// This is additional to the corpus and single-query workspace. Returns
    /// zero before batch workspace is reserved; excludes compiler/runtime
    /// bookkeeping and returned host neighbor vectors.
    pub fn batch_workspace_bytes(&self) -> usize {
        self.batch.as_ref().map_or(0, |s| {
            s.query.buffer().binding().len()
                + s.packed_query.as_ref().map_or(0, |b| b.binding().len())
                + s.readback.buffer().binding().len()
                + s.scores.binding().len()
                + s.pruned_counts.binding().len()
                + [&s.candidates[0], &s.candidates[1], &s.running, &s.pruned]
                    .iter()
                    .map(|(a, b)| a.binding().len() + b.binding().len())
                    .sum::<usize>()
        })
    }

    /// Reserve and compile workspace for a batch of `query_count` queries.
    ///
    /// `search_batch` calls this automatically. Call it during setup to exclude
    /// allocation and compilation from the first batch. Scan widths are rounded
    /// to 8, 16, 32, 64, 128, or 256; selection omits padded query rows for every k.
    /// Both are cached and workspace is retained.
    /// Score storage is capped at 64 MiB: up to 262,144 corpus rows at widths
    /// through 64, 131,072 at width 128, and 65,536 at width 256. Tile size follows
    /// the largest reserved width, including when later queries use fewer rows.
    /// At width 64 this uses about 68 MiB for k=5 or 323 MiB for k=1,024, plus
    /// query storage (96 KiB at 384 dimensions). At width 256, the corresponding
    /// sizes are about 74 MiB and 332 MiB plus query storage (576 KiB, including
    /// packed halves).
    /// A one-query batch uses `search`.
    ///
    /// # Errors
    /// `query_count` must be 1–256 and `k` must be 1–1,024. Allocation,
    /// synchronization, and compiler failures propagate as errors.
    pub fn reserve_batch(&mut self, query_count: usize, k: usize) -> Result<()> {
        if !(1..=MAX_BATCH).contains(&query_count) {
            return Err(invalid("query_count must be in 1..=256"));
        }
        if !(1..=MAX_K).contains(&k) {
            return Err(invalid("k must be in 1..=1024"));
        }
        if query_count == 1 || self.is_empty() {
            return self.reserve_search(k);
        }
        let width = query_count.next_power_of_two().max(8);
        let query_count = selection_plan_width(query_count, k.min(self.count));
        let capacity = k.min(self.count).next_power_of_two();
        if self.batch.as_ref().is_some_and(|s| {
            s.width >= width
                && s.k >= capacity
                && s.plans
                    .iter()
                    .any(|p| p.width == width && p.selections.contains_key(&query_count))
        }) {
            return Ok(());
        }
        self.stream.synchronize()?;
        if self
            .batch
            .as_ref()
            .is_none_or(|s| s.width < width || s.k < capacity)
        {
            let old_width = self.batch.as_ref().map_or(0, |s| s.width);
            let old_k = self.batch.as_ref().map_or(0, |s| s.k);
            let reserved_width = width.max(old_width);
            // Size by corpus capacity and retained query width. In particular,
            // growing k after a smaller batch must not expand a wide workspace
            // back to 262,144 rows and multiply its score storage.
            let tile_rows = batch_tile_rows(self.corpus.capacity_range().end, reserved_width);
            let mut scratch = BatchScratch::new(
                &self.stream,
                reserved_width,
                capacity.max(old_k),
                tile_rows,
                self.padded,
            )?;
            if let Some(old) = self.batch.take() {
                scratch.plans = old.plans;
            }
            self.batch = Some(scratch);
        }
        if let Some(plan) = self
            .batch
            .as_mut()
            .unwrap()
            .plans
            .iter_mut()
            .find(|p| p.width == width)
        {
            if let std::collections::hash_map::Entry::Vacant(entry) =
                plan.selections.entry(query_count)
            {
                let (selection, reports) = crate::selection::SelectionPlan::new(
                    &self.compiler,
                    &self.stream,
                    query_count,
                    TILE_ROWS,
                )?;
                entry.insert(selection);
                self.reports.extend(reports);
            }
            return Ok(());
        }
        let mut reports = Vec::new();
        let mut build = |source, mut spec: hrx::loom::Specialization, queries: usize| {
            spec.set_config("db.batch", queries.to_string());
            if !spec.symbol().starts_with("batch_scan") && spec.symbol() != "batch_query_pack" {
                spec.set_config("db.select.limit", TILE_ROWS.to_string());
            }
            let (kernel, report) = compile(&self.compiler, &self.stream, source, spec)?;
            reports.push(report);
            Ok::<_, Error>(kernel)
        };
        let mut scan_spec = kernels::named_spec("batch_scan");
        scan_spec.set_config("db.scan.dimensions", self.padded.to_string());
        let scan = build(kernels::BATCH_SCAN, scan_spec, width)?;
        let mut pruned_spec = kernels::named_spec("batch_scan_pruned");
        pruned_spec.set_config("db.scan.dimensions", self.padded.to_string());
        let scan_pruned = build(kernels::BATCH_SCAN, pruned_spec, width)?;
        let query_pack = if width >= 128 {
            let mut spec = kernels::named_spec("batch_query_pack");
            spec.set_config("db.scan.dimensions", self.padded.to_string());
            Some(build(kernels::BATCH_QUERY_PACK, spec, width)?)
        } else {
            None
        };
        let mut pruned = |symbol: &str| {
            let mut spec = hrx::loom::Specialization::new(symbol);
            spec.set_report(hrx::loom::ReportMode::Summary);
            let (kernel, report) = compile(&self.compiler, &self.stream, kernels::THRESHOLD, spec)?;
            reports.push(report);
            Ok::<_, Error>(kernel)
        };
        #[cfg(test)]
        let compact = pruned("threshold_compact")?;
        let overflow_reduce = pruned("overflow_reduce")?;
        let candidate_merge = pruned("candidate_merge")?;
        let (selection, selection_reports) = crate::selection::SelectionPlan::new(
            &self.compiler,
            &self.stream,
            query_count,
            TILE_ROWS,
        )?;
        reports.extend(selection_reports);
        self.batch.as_mut().unwrap().plans.push(BatchPlan {
            width,
            scan,
            query_pack,
            scan_pruned,
            selections: std::collections::HashMap::from([(query_count, selection)]),
            #[cfg(test)]
            compact,
            overflow_reduce,
            candidate_merge,
        });
        self.reports.extend(reports);
        Ok(())
    }

    /// Search up to 256 row-major FP32 queries, sharing corpus reads across them.
    ///
    /// `queries` contains `batch_size * self.dimensions()` components. Results
    /// retain query order and use the same score/ID ordering as [`Self::search`].
    /// gfx1151 uses a tiled FP16 WMMA kernel; gfx906 uses a wave64 SIMT
    /// kernel. Device selection maintains one running top-k per query, and
    /// after the first tile sorts only the rows that beat each query's running
    /// k-th score. No full corpus × batch score matrix or host-side selection is
    /// used. Queries are normalized in FP32, then narrowed to FP16 for the scan,
    /// with FP32 accumulation: each cosine is within 2^-11 of the FP32 scan's
    /// that [`Self::search`] uses, so rankings of near-ties can differ from it.
    ///
    /// An empty batch returns an empty vector. First use of a query width may
    /// allocate and compile; [`Self::reserve_batch`] can prepare it in advance.
    /// The latest query count, effective k and exclusion mode reuse a recorded
    /// command graph. The first search for a shape records it; workspace growth
    /// and [`Self::set_corpus`] invalidate it. Query and exclusion contents can
    /// change between replays without rebuilding the graph.
    ///
    /// ```no_run
    /// # use hrxdb::{Device, Searcher};
    /// # fn main() -> hrxdb::Result<()> {
    /// let device = Device::open(0)?;
    /// let mut db = Searcher::build(&device, 3, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])?;
    /// db.reserve_batch(2, 5)?;
    /// let queries = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    /// let results = db.search_batch(&queries, 5)?;
    /// assert_eq!(results[0][0].id, 0);
    /// assert_eq!(results[1][0].id, 1);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Rejects incomplete rows, more than 256 queries, k outside 1–1,024, and
    /// nonfinite or zero-norm queries. All queries are validated before execution.
    /// Runtime and compilation failures propagate as errors.
    pub fn search_batch(&mut self, queries: &[f32], k: usize) -> Result<Vec<Vec<Neighbor>>> {
        self.search_batch_excluding(queries, k, &[])
    }

    /// Search a batch with one shared set of excluded insertion IDs.
    ///
    /// Exclusions may be unsorted and repeated, apply only to this call, and
    /// compose with sharding and all supported k values. Each query returns
    /// `min(k, remaining_rows)` matches. Only final neighbors are read back.
    /// Input requirements and errors match [`Self::search_batch`]; out-of-range
    /// excluded IDs are also rejected.
    pub fn search_batch_excluding(
        &mut self,
        queries: &[f32],
        k: usize,
        excluded: &[u32],
    ) -> Result<Vec<Vec<Neighbor>>> {
        let mut output = Vec::new();
        self.search_batch_excluding_into(queries, k, excluded, &mut output)?;
        Ok(output)
    }

    /// Replace a reusable batch output, retaining the capacity of surviving rows.
    /// Invalid input leaves output unchanged; runtime failures may partially write it.
    pub fn search_batch_into(
        &mut self,
        queries: &[f32],
        k: usize,
        output: &mut Vec<Vec<Neighbor>>,
    ) -> Result<()> {
        self.search_batch_excluding_into(queries, k, &[], output)
    }

    /// Batch search with shared exclusions into reusable host output.
    pub fn search_batch_excluding_into(
        &mut self,
        queries: &[f32],
        k: usize,
        excluded: &[u32],
        result: &mut Vec<Vec<Neighbor>>,
    ) -> Result<()> {
        self.search_batch_impl(queries, k, excluded, result, None)
    }

    pub(crate) fn search_batch_impl(
        &mut self,
        queries: &[f32],
        k: usize,
        excluded: &[u32],
        result: &mut Vec<Vec<Neighbor>>,
        profile: Option<&mut Option<ExecutionProfile>>,
    ) -> Result<()> {
        let count = batch_size(self.dimensions, queries.len(), k)?;
        if excluded.iter().any(|&id| id as usize >= self.count) {
            return Err(invalid("excluded ID is outside the index"));
        }
        let mut lengths = [0.0; MAX_BATCH];
        for (i, row) in queries.chunks_exact(self.dimensions).enumerate() {
            lengths[i] = norm(row, self.dimensions)?;
        }
        result.resize_with(count, Vec::new);
        for row in result.iter_mut() {
            row.clear();
        }
        if count == 0 {
            return Ok(());
        }
        if self.is_empty() {
            return Ok(());
        }
        if count == 1 {
            return self.search_impl(queries, k, excluded, &mut result[0], profile);
        }
        self.stream.synchronize()?;
        let mut remaining = self.count;
        if !excluded.is_empty() {
            // SAFETY: the stream is complete and the bitmap is exclusively owned.
            let bitmap = unsafe { self.exclusions.bytes_mut() };
            bitmap.fill(0);
            for &id in excluded {
                let byte = &mut bitmap[id as usize / 8];
                let bit = 1 << (id % 8);
                if *byte & bit == 0 {
                    *byte |= bit;
                    remaining -= 1;
                }
            }
        }
        if !excluded.is_empty() {
            // SAFETY: no device work has been submitted since synchronization.
            unsafe { self.exclusions.publish()? };
        }
        let k = k.min(remaining);
        if k == 0 {
            return Ok(());
        }
        self.reserve_batch(count, k)?;
        let width = count.next_power_of_two().max(8);
        let scratch = self.batch.as_mut().unwrap();
        // SAFETY: this call synchronized before preparing exclusions/reserving
        // workspace; no GPU work has been submitted since that synchronization.
        let bytes = unsafe { scratch.query.bytes_mut() };
        bytes.fill(0);
        for (q, row) in queries.chunks_exact(self.dimensions).enumerate() {
            for (dim, &value) in row.iter().enumerate() {
                let at = (dim * width + q) * 4;
                bytes[at..at + 4]
                    .copy_from_slice(&((value as f64 / lengths[q]) as f32).to_le_bytes());
            }
        }
        // SAFETY: the query remains exclusively host-owned here.
        unsafe { scratch.query.publish()? };
        let bytes = count * k * 4;
        let exclusions = (!excluded.is_empty()).then(|| self.exclusions.buffer().binding());
        if let Some(profile) = profile {
            let start = Instant::now();
            let mut commands = Commands::profile(&self.stream)?;
            scratch.search_commands(&self.corpus, exclusions, count, k, &mut commands)?;
            let (graph, commands) = commands.finish_profiled()?;
            *profile = Some(profiling::replay(
                &mut self.stream,
                graph,
                commands,
                start.elapsed().as_secs_f64() * 1000.0,
            )?);
        } else {
            scratch.replay(&mut self.stream, &self.corpus, exclusions, count, k)?;
        }
        // SAFETY: the stream completed both copies to this owned readback buffer.
        let readback = unsafe { scratch.readback.bytes()? };
        for (q, neighbors) in result.iter_mut().enumerate() {
            neighbors.reserve(k);
            for rank in 0..k {
                let at = (q * k + rank) * 4;
                let similarity = f32::from_le_bytes(readback[at..at + 4].try_into().unwrap());
                let id =
                    u32::from_le_bytes(readback[bytes + at..bytes + at + 4].try_into().unwrap());
                if similarity != f32::NEG_INFINITY {
                    neighbors.push(Neighbor { id, similarity });
                }
            }
        }
        Ok(())
    }
}

fn select_tile<'a>(
    commands: &mut Commands<'a>,
    scratch: &'a BatchScratch,
    plan: &'a BatchPlan,
    rows: usize,
    start: usize,
    k: usize,
    queries: usize,
) -> Result<usize> {
    crate::selection::select_score_commands(
        commands,
        &scratch.candidates,
        &plan.selections[&selection_plan_width(queries, k)],
        crate::selection::SelectionInput {
            scores: scratch.scores.binding(),
            rows,
            start,
            k,
            batch: queries,
        },
    )
}

impl BatchScratch {
    fn replay(
        &mut self,
        stream: &mut Stream,
        corpus: &Corpus,
        exclusions: Option<hrx::View<'_>>,
        count: usize,
        k: usize,
    ) -> Result<()> {
        #[cfg(test)]
        if self.immediate {
            self.search_commands(
                corpus,
                exclusions,
                count,
                k,
                &mut Commands::immediate(stream),
            )?;
            return stream.synchronize();
        }
        let masked = exclusions.is_some();
        if !self
            .search_graph
            .as_ref()
            .is_some_and(|(queries, cached_k, mask, _)| {
                (*queries, *cached_k, *mask) == (count, k, masked)
            })
        {
            self.search_graph = None;
            let mut commands = Commands::record(stream)?;
            self.search_commands(corpus, exclusions, count, k, &mut commands)?;
            self.search_graph = Some((count, k, masked, commands.finish()?));
        }
        stream.launch(&mut self.search_graph.as_mut().unwrap().3)?;
        stream.synchronize()?;
        Ok(())
    }

    fn search_commands<'a>(
        &'a self,
        corpus: &'a Corpus,
        exclusions: Option<hrx::View<'a>>,
        count: usize,
        k: usize,
        commands: &mut Commands<'a>,
    ) -> Result<()> {
        self.scan_commands(
            corpus,
            self.query.buffer().binding(),
            exclusions,
            count,
            k,
            commands,
        )?;
        let bytes = count * k * 4;
        commands.copy(
            self.readback.buffer().try_slice(0, bytes)?,
            self.running.0.try_slice(0, bytes)?,
        )?;
        commands.copy(
            self.readback.buffer().try_slice(bytes, bytes)?,
            self.running.1.try_slice(0, bytes)?,
        )?;
        Ok(())
    }

    pub(crate) fn scan(
        &self,
        stream: &Stream,
        corpus: &Corpus,
        query: hrx::View<'_>,
        exclusions: Option<hrx::View<'_>>,
        queries: usize,
        k: usize,
    ) -> Result<()> {
        self.scan_commands(
            corpus,
            query,
            exclusions,
            queries,
            k,
            &mut Commands::immediate(stream),
        )
    }

    fn scan_commands<'a>(
        &'a self,
        corpus: &'a Corpus,
        query: hrx::View<'a>,
        exclusions: Option<hrx::View<'a>>,
        queries: usize,
        k: usize,
        commands: &mut Commands<'a>,
    ) -> Result<()> {
        let width = queries.next_power_of_two().max(8);
        // Selection strides depend on corpus rows and k, not the query count.
        // A prefix of the compiled query grid skips unused padded queries while
        // retaining the same kernels when the real count changes within a width.
        #[cfg(test)]
        let queries = if self.padded_selection {
            selection_plan_width(queries, k)
        } else {
            queries
        };
        let plan = self.plans.iter().find(|p| p.width == width).unwrap();

        let query = if let Some(pack) = &plan.query_pack {
            let packed = self.packed_query.as_ref().unwrap().binding();
            // SAFETY: normalization produced width * padded FP32 values,
            // including zero padding. The destination reserves as many halves.
            // Commands orders this conversion before every scan in the search.
            unsafe {
                commands.dispatch(
                    pack,
                    [(width * corpus.padded_dimensions() / 1024) as u32, 1, 1],
                    pack.info().workgroup_size,
                    &Constants::new(),
                    &[query, packed],
                )?;
            }
            packed
        } else {
            query
        };

        // The first tile is selected in full into the running lists. Every
        // later tile keeps only scores above its query's running k-th and
        // merges those in place: see `kernels/threshold_select.loom`.
        let bytes = queries * k * 4;
        let mut started = false;
        for shard in &corpus.inner.shards {
            for local in (0..shard.count).step_by(self.tile_rows) {
                let rows = (shard.count - local).min(self.tile_rows);
                let start = shard.start + local;
                let mut constants = Constants::new();
                constants.push(rows as u32)?;
                constants.push(u32::from(exclusions.is_some()))?;
                constants.push(start as u32)?;
                constants.push(corpus.len() as u32)?;
                let fused = started;
                #[cfg(test)]
                let fused = fused && !self.separate_compact;
                let bindings = [
                    shard.vectors(corpus.padded_dimensions(), local, rows)?,
                    query,
                    shard.inverse_norms(local, rows)?,
                    exclusions.unwrap_or(self.scores.binding()),
                    self.scores.binding(),
                    self.running.0.binding(),
                    self.pruned_counts.binding(),
                    self.pruned.0.binding(),
                    self.pruned.1.binding(),
                ];
                if fused {
                    constants.push(queries as u32)?;
                    constants.push(k as u32)?;
                    constants.push(PRUNED as u32)?;
                }
                let scan_grid = [(rows.div_ceil(64) * width.div_ceil(64)) as u32, 1, 1];
                // SAFETY: the tile belongs to this shard, has at most TILE_ROWS
                // rows, and its dimensions match the compiled kernel. The query
                // and score buffers reserve width rows. Norms use local row
                // offsets; the exclusion bitmap uses global insertion IDs.
                // Later tiles also read the immutable running k-th score and
                // append at most PRUNED candidates per live query. All counters
                // were reset by the previous tile's merge; dense scores remain
                // available for the existing exact overflow reduction.
                unsafe {
                    commands.dispatch(
                        if fused { &plan.scan_pruned } else { &plan.scan },
                        scan_grid,
                        plan.scan.info().workgroup_size,
                        &constants,
                        if fused { &bindings } else { &bindings[..5] },
                    )?;
                }
                if !started {
                    let output = select_tile(commands, self, plan, rows, start, k, queries)?;
                    commands.copy(
                        self.running.0.try_slice(0, bytes)?,
                        self.candidates[output].0.try_slice(0, bytes)?,
                    )?;
                    commands.copy(
                        self.running.1.try_slice(0, bytes)?,
                        self.candidates[output].1.try_slice(0, bytes)?,
                    )?;
                    started = true;
                    continue;
                }
                #[cfg(test)]
                if !fused {
                    let mut compact = Constants::new();
                    compact.push(rows as u32)?;
                    compact.push(queries as u32)?;
                    compact.push(k as u32)?;
                    compact.push(start as u32)?;
                    compact.push(PRUNED as u32)?;
                    // SAFETY: scores hold queries*rows entries, the pruned
                    // buffers queries*PRUNED, and running queries*k entries.
                    // The preceding merge reset all counts before this tile.
                    unsafe {
                        commands.dispatch(
                            &plan.compact,
                            [rows.div_ceil(1024) as u32, queries as u32, 1],
                            [256, 1, 1],
                            &compact,
                            &[
                                self.scores.binding(),
                                self.running.0.binding(),
                                self.pruned_counts.binding(),
                                self.pruned.0.binding(),
                                self.pruned.1.binding(),
                            ],
                        )?;
                    }
                }
                // Overflowed queries reduce disjoint 4,096-row blocks in
                // parallel. Each pass keeps k per block, so the final merge
                // sees at most PRUNED entries instead of serializing a tile.
                // Other queries skip these kernels before reading score data.
                let mut remaining = rows;
                let mut overflow = (&self.scores, &self.scores);
                let mut output = 0;
                let mut first = true;
                while remaining > PRUNED {
                    let groups = remaining.div_ceil(PRUNED);
                    let mut reduce = Constants::new();
                    reduce.push(remaining as u32)?;
                    reduce.push(queries as u32)?;
                    reduce.push(k as u32)?;
                    reduce.push(u32::from(first))?;
                    reduce.push(start as u32)?;
                    reduce.push(PRUNED as u32)?;
                    let dest = &self.candidates[output];
                    // SAFETY: disjoint inputs/outputs, queries*remaining inputs,
                    // queries*groups*k output capacity. The first pass assigns
                    // IDs; later passes read the preceding pass's score/ID pair.
                    unsafe {
                        commands.dispatch(
                            &plan.overflow_reduce,
                            [groups as u32, queries as u32, 1],
                            [256, 1, 1],
                            &reduce,
                            &[
                                self.pruned_counts.binding(),
                                overflow.0.binding(),
                                overflow.1.binding(),
                                dest.0.binding(),
                                dest.1.binding(),
                            ],
                        )?;
                    }
                    overflow = (&dest.0, &dest.1);
                    output = 1 - output;
                    remaining = groups * k;
                    first = false;
                }
                let mut merge = Constants::new();
                merge.push(queries as u32)?;
                merge.push(k as u32)?;
                merge.push(PRUNED as u32)?;
                merge.push(remaining as u32)?;
                // SAFETY: overflow is read only when the counter exceeds
                // PRUNED, which implies rows > PRUNED and at least one reduction
                // pass. That pass produced queries*remaining sorted candidates.
                // Counts are reset only after all reduction passes consume them.
                unsafe {
                    commands.dispatch(
                        &plan.candidate_merge,
                        [queries as u32, 1, 1],
                        [256, 1, 1],
                        &merge,
                        &[
                            self.pruned_counts.binding(),
                            self.pruned.0.binding(),
                            self.pruned.1.binding(),
                            self.running.0.binding(),
                            self.running.1.binding(),
                            overflow.0.binding(),
                            overflow.1.binding(),
                        ],
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires gfx1151 or gfx906"]
    fn cached_batch_replays_follow_queries_shapes_masks_and_snapshots() -> Result<()> {
        let device = Device::open(0)?;
        let mut corpus = Corpus::build(
            &device,
            3,
            (0..2057).map(|i| [1.0, (i % 17) as f32 - 8.0, (i % 11) as f32 - 5.0]),
        )?;
        let mut cached = corpus.searcher()?;
        let mut immediate = corpus.searcher()?;
        for snapshot in 0..3 {
            if snapshot == 1 {
                // Same dimensions, count, and capacity; bindings still change.
                corpus = corpus.update(&[0, 1024, 2056], [[0.0, 1.0, 0.0]; 3])?;
            } else if snapshot == 2 {
                corpus = corpus.append([[0.0, 0.0, 1.0]; 31])?;
            }
            cached.set_corpus(corpus.clone())?;
            immediate.set_corpus(corpus.clone())?;
            assert!(
                cached
                    .batch
                    .as_ref()
                    .is_none_or(|b| b.search_graph.is_none())
            );
            for (iteration, (count, k, masked)) in [
                (3, 5, false),
                (3, 5, false),
                (4, 5, false),
                (4, 5, true),
                (4, 5, true),
                (33, 5, false),
                (34, 5, false),
                (60, 32, true),
                (60, 33, true),
                (3, 1024, false),
                (3, 10, true),
                (3, 10, false),
                (1, 5, false),
                (0, 5, false),
                (3, 5, false),
            ]
            .into_iter()
            .enumerate()
            {
                let queries: Vec<_> = (0..count)
                    .flat_map(|q| {
                        [
                            1.0,
                            ((q + iteration) % 7) as f32 - 3.0,
                            (iteration % 5) as f32 - 2.0,
                        ]
                    })
                    .collect();
                let exclusions = if masked {
                    vec![iteration as u32, 1024, 2056, iteration as u32]
                } else {
                    Vec::new()
                };
                if count > 1 {
                    immediate.reserve_batch(count, k)?;
                    immediate.batch.as_mut().unwrap().immediate = true;
                    immediate.batch.as_mut().unwrap().padded_selection = true;
                }
                let expected = immediate.search_batch_excluding(&queries, k, &exclusions)?;
                let actual = cached.search_batch_excluding(&queries, k, &exclusions)?;
                assert_eq!(
                    actual, expected,
                    "snapshot={snapshot} iteration={iteration}"
                );
                for (a, b) in actual.iter().flatten().zip(expected.iter().flatten()) {
                    assert_eq!(a.similarity.to_bits(), b.similarity.to_bits());
                }
                if count > 1 {
                    let graph = cached
                        .batch
                        .as_ref()
                        .unwrap()
                        .search_graph
                        .as_ref()
                        .unwrap();
                    assert_eq!((graph.0, graph.1, graph.2), (count, k, masked));
                }
            }
            let excluded: Vec<_> = (0..corpus.len() as u32).collect();
            assert!(
                cached
                    .search_batch_excluding(&[1.0; 9], 10, &excluded)?
                    .iter()
                    .all(Vec::is_empty)
            );
            // The same masked shape can have a different effective k.
            let excluded: Vec<_> = (2..corpus.len() as u32).collect();
            assert_eq!(
                cached.search_batch_excluding(&[1.0; 9], 10, &excluded)?,
                immediate.search_batch_excluding(&[1.0; 9], 10, &excluded)?
            );
            assert_eq!(
                cached
                    .batch
                    .as_ref()
                    .unwrap()
                    .search_graph
                    .as_ref()
                    .unwrap()
                    .1,
                2
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires gfx1151 or gfx906"]
    fn shorter_final_dispatch_has_correct_scores_and_ids() -> Result<()> {
        let device = Device::open(0)?;
        for tail in [1usize, 2, 3, 4, 31, 65, 66, 67] {
            let count = TILE_ROWS + tail;
            let row = |r: usize| -> [f32; 3] {
                if r < TILE_ROWS {
                    [1.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, ((r - TILE_ROWS) % 7) as f32 / 8.0]
                }
            };
            let encoded = (0..count).map(|r| {
                row(r)
                    .into_iter()
                    .flat_map(|x| f16::from_f32(x).to_le_bytes())
                    .collect::<Vec<_>>()
            });
            let mut db = Searcher::build_fp16(&device, 3, encoded)?;
            // Exercise cached wide -> narrow -> wide query plans as well as
            // a final corpus tile smaller than all preceding dispatches.
            for batch in [
                60usize, 2, 3, 4, 8, 17, 33, 64, 65, 127, 128, 129, 255, 256, 9, 3,
            ] {
                let queries: Vec<f32> = (0..batch)
                    .flat_map(|q| {
                        [
                            0.0,
                            if q % 2 == 0 { 1.0 } else { -1.0 },
                            (q % 5) as f32 / 8.0,
                        ]
                    })
                    .collect();
                let results = db.search_batch(&queries, 5)?;
                let mut bytes = vec![0u8; batch * tail * 4];
                db.stream.read_blocking(
                    db.batch
                        .as_ref()
                        .unwrap()
                        .scores
                        .try_slice(0, bytes.len())?,
                    &mut bytes,
                )?;
                for (q, query) in queries.as_chunks::<3>().0.iter().enumerate() {
                    let qnorm = norm(query, 3)?;
                    for r in 0..tail {
                        let x = row(TILE_ROWS + r);
                        let inv = (1.0 / norm(&x, 3)?) as f32;
                        let expected = x
                            .iter()
                            .zip(query)
                            .map(|(&x, &y)| {
                                x as f64 * f16::from_f32((y as f64 / qnorm) as f32).to_f64()
                            })
                            .sum::<f64>()
                            * inv as f64;
                        let at = (q * tail + r) * 4;
                        let actual = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                        assert!(
                            actual.is_finite() && (actual as f64 - expected).abs() < 3e-6,
                            "tail={tail}, batch={batch}, query={q}, row={r}: {actual} vs {expected}"
                        );
                    }
                    if q % 2 == 0 {
                        assert!(
                            results[q]
                                .iter()
                                .take(tail.min(5))
                                .all(|n| n.id as usize >= TILE_ROWS)
                        );
                    } else {
                        assert_eq!(
                            results[q].iter().map(|n| n.id).collect::<Vec<_>>(),
                            vec![0, 1, 2, 3, 4]
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn validates_batch_shape_without_gpu() {
        assert_eq!(batch_size(3, 0, 5).unwrap(), 0);
        assert_eq!(batch_size(3, 180, 5).unwrap(), 60);
        assert_eq!(batch_size(3, 192, 1024).unwrap(), 64);
        for (values, k) in [
            (1, 5),
            (181, 5),
            ((MAX_BATCH + 1) * 3, 5),
            (0, 0),
            (3, 1025),
        ] {
            assert!(batch_size(3, values, k).is_err());
        }
    }

    #[test]
    #[ignore = "requires gfx1151 or gfx906"]
    fn tiled_batches_merge_global_ids_and_shared_exclusions() -> Result<()> {
        let device = Device::open(0)?;
        let rows: Vec<_> = (0..2065)
            .map(|i| {
                let mut row = [0.0; 3];
                row[i % 3] = if i % 7 == 0 { -1.0 } else { 1.0 };
                row
            })
            .collect();
        let mut db = Searcher::build_encoded(
            &device,
            3,
            &rows,
            ScanConfig::default(),
            1031 * 128,
            |row, d, p, bytes| encode(*row, d, p, bytes),
        )?;
        assert_eq!(db.shard_count(), 3);
        let queries: Vec<_> = (0..256).flat_map(|i| rows[i]).collect();
        db.reserve_batch(256, 1024)?;
        // Force several short, unaligned tiles in each unaligned shard. This
        // exercises masks crossing word boundaries and k larger than a tile.
        db.batch.as_mut().unwrap().tile_rows = 257;
        let all: Vec<_> = (0..db.len() as u32).collect();
        let some = [0, 7, 8, 31, 32, 33, 256, 257, 1030, 1031, 1032, 2064, 1031];
        for excluded in [&[][..], &some, &all[2..], &all] {
            for k in [1, 5, 32, 33, 1024] {
                for count in [3usize, 60, 65, 128, 129, 255, 256, 4] {
                    let queries = &queries[..count * 3];
                    let batch = db.search_batch_excluding(queries, k, excluded)?;
                    for (actual, query) in batch.iter().zip(queries.as_chunks::<3>().0) {
                        assert_eq!(*actual, db.search_excluding(query, k, excluded)?);
                    }
                }
            }
        }
        assert_eq!(
            db.search_batch(&queries, 5)?[0],
            db.search(&queries[..3], 5)?
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires gfx1151 or gfx906"]
    fn batch_validates_all_queries_and_reuses_workspace() -> Result<()> {
        let device = Device::open(0)?;
        let mut db = Searcher::build(&device, 3, [[1.0, 0.0, 0.0]; 67])?;
        assert_eq!(db.batch_workspace_bytes(), 0);
        let valid = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        for bad in [
            vec![1.0],
            vec![1.0; (MAX_BATCH + 1) * 3],
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, f32::NAN, 0.0, 0.0],
            vec![f32::INFINITY; 6],
        ] {
            assert!(db.search_batch(&bad, 5).is_err());
        }
        assert_eq!(db.batch_workspace_bytes(), 0);
        assert!(db.search_batch(&[], 0).is_err());
        assert!(db.search_batch(&valid, 1025).is_err());
        assert!(db.search_batch_excluding(&valid, 5, &[67]).is_err());
        assert!(db.search_batch(&[], 5)?.is_empty());
        for size in [0, MAX_BATCH + 1] {
            assert!(db.reserve_batch(size, 5).is_err());
        }
        assert!(db.reserve_batch(2, 0).is_err());
        db.reserve_batch(60, 1024)?;
        let bytes = db.batch_workspace_bytes();
        let first = db.search_batch(&valid, 5)?;
        let reports = db.compilation_reports().len();
        assert_eq!(db.search_batch(&valid, 5)?, first);
        assert_eq!(db.compilation_reports().len(), reports);
        assert_eq!(db.batch_workspace_bytes(), bytes);
        db.reserve_batch(33, 5)?;
        let reports = db.compilation_reports().len();
        db.reserve_batch(34, 5)?;
        db.reserve_batch(60, 32)?;
        assert_eq!(db.compilation_reports().len(), reports);
        assert!(first[0].iter().all(|n| n.similarity == 1.0));
        assert!(first[1].iter().all(|n| n.similarity == 0.0));
        let mut empty = Searcher::build(&device, 3, std::iter::empty::<[f32; 3]>())?;
        assert_eq!(empty.search_batch(&valid, 1024)?, vec![vec![], vec![]]);
        assert!(empty.search_batch(&[0.0; 6], 5).is_err());
        assert!(empty.search_batch_excluding(&valid, 5, &[0]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires gfx1151 or gfx906"]
    fn batch_scores_match_fp16_cpu_reference() -> Result<()> {
        let device = Device::open(0)?;
        for d in [1usize, 3, 127, 769] {
            let rows: Vec<Vec<f32>> = (0..67)
                .map(|i| {
                    (0..d)
                        .map(|j| {
                            if i == 0 {
                                f16::from_bits(1).to_f32()
                            } else if i == 1 {
                                65504.0
                            } else {
                                f16::from_f32(((i * 37 + j * 17) % 101) as f32 - 49.25).to_f32()
                            }
                        })
                        .collect()
                })
                .collect();
            let raw: Vec<Vec<u8>> = rows
                .iter()
                .map(|r| {
                    r.iter()
                        .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                        .collect()
                })
                .collect();
            let mut db = Searcher::build_fp16(&device, d, &raw)?;
            for batch in [2usize, 3, 4, 8, 9, 17, 33, 64, 3] {
                let queries: Vec<_> = (0..batch)
                    .flat_map(|q| (0..d).map(move |j| ((q * 43 + j * 11) % 97) as f32 - 47.25))
                    .collect();
                db.search_batch(&queries, 5)?;
                let scratch = db.batch.as_ref().unwrap();
                let mut bytes = vec![0; batch * rows.len() * 4];
                db.stream
                    .read_blocking(scratch.scores.try_slice(0, bytes.len())?, &mut bytes)?;
                for (q, query) in queries.chunks_exact(d).enumerate() {
                    let length = norm(query, d)?;
                    for (r, row) in rows.iter().enumerate() {
                        let inverse = (1.0 / norm(row, d)?) as f32;
                        let expected: f64 = row
                            .iter()
                            .zip(query)
                            .map(|(&x, &y)| {
                                x as f64 * f16::from_f32((y as f64 / length) as f32).to_f64()
                            })
                            .sum::<f64>()
                            * inverse as f64;
                        let at = (q * rows.len() + r) * 4;
                        let actual = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                        // The matrix cores carry an all-subnormal row (row 0,
                        // every component 2^-24) at 2^-14 relative precision;
                        // every normal row matches the FP16-query reference.
                        let bound = if r == 0 { 2f64.powi(-14) * 1.001 } else { 3e-6 };
                        assert!(
                            (actual as f64 - expected).abs() <= bound * expected.abs().max(1.0),
                            "d={d} batch={batch} q={q} r={r}: {actual} vs {expected}"
                        );
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "batch_bench.rs"]
mod bench;

#[cfg(test)]
#[path = "batch_threshold_tests.rs"]
mod threshold_tests;

#[cfg(test)]
#[path = "batch_wide_tests.rs"]
mod wide_tests;
