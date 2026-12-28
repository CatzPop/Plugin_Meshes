//! What the texture feedback draws of the batch ([`FeedbackDrawsPass`]) and
//! of the offered instances ([`ClassicFeedbackDrawsPass`]): of every indirect
//! record, the part of its instances this run measures
//! (`helio_mats::feedback::FeedbackSlice`), so the pass costs a share of the
//! geometry it mirrors, the same in every frame.

use std::sync::{Arc, Mutex};

use helio_core::graph::ports::{Contract, Io, Opt, Port, PortDecl, Ports, Value};
use helio_core::{
    PassContext, PassIo, PortReads, PrepareContext, RenderPass, Result as HelioResult,
};
use helio_mesh_api::{
    ClassicSourceBuffers, ClassicSources, CulledBatchFrameData, DrawSegments, CULLED_BATCH,
};

/// Bytes of one indirect draw (`DrawIndexedIndirectArgs`).
const DRAW_BYTES: u64 = std::mem::size_of::<helio_mesh_api::DrawIndexedIndirectArgs>() as u64;
/// `cs_slice`'s workgroup.
const WORKGROUP: u32 = 64;

/// The culled batch's segments over this run's part of their instances.
pub const FEEDBACK_DRAWS: Contract<Value<DrawSegments>> =
    Contract::value("mesh_feedback_draws", "helio.meshes.feedback_draws");

/// [`FeedbackDrawsPass`]'s ports.
#[derive(Clone, Copy)]
pub struct FeedbackDrawsPorts {
    culled: Port<Value<CulledBatchFrameData>>,
    table: Opt<Value<helio_mats::table::MaterialTable>>,
    out: Port<Value<DrawSegments>>,
}

impl Ports for FeedbackDrawsPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            culled: io.read("culled_batch", CULLED_BATCH),
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
            out: io.publish("mesh_feedback_draws", FEEDBACK_DRAWS),
        }
    }
}

/// `feedback_draws.wgsl`'s `Params`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    records: u32,
    slice: u32,
    share: u32,
    _pad: u32,
}

/// The compute program: records in, their sliced copy out.
pub struct SliceProgram {
    pipeline: helio_core::shader::DeferredCompute,
    params: wgpu::Buffer,
    /// One group a slot ([`Self::record_slot`]): each keeps its own buffers.
    binds: Vec<helio_core::CachedBindGroup>,
}

impl SliceProgram {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = helio_core::shader::module_with(
            device,
            "Mesh Feedback Draws",
            helio_core::include_wgsl!("../shaders/feedback_draws.wgsl"),
            &[],
        );
        Self {
            pipeline: helio_core::shader::create_compute_pipeline_deferred(
                device,
                wgpu::ComputePipelineDescriptor {
                    label: Some("Mesh Feedback Draws"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("cs_slice"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ),
            params: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Mesh Feedback Draws Params"),
                size: std::mem::size_of::<Params>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            binds: Vec::new(),
        }
    }

    /// The parameters of a run over `records` records.
    pub fn write(
        &self,
        queue: &wgpu::Queue,
        records: u32,
        slice: helio_mats::feedback::FeedbackSlice,
    ) {
        let params = Params {
            records,
            slice: slice.index,
            share: slice.of.max(1),
            _pad: 0,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
    }

    /// Records the copy of `records` records of `draws` into `sliced`.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        pass: &mut helio_core::ComputeCmds<'_>,
        records: u32,
        draws: &wgpu::Buffer,
        sliced: &wgpu::Buffer,
    ) {
        self.record_slot(device, pass, 0, records, draws, sliced);
    }

    /// [`Self::record`] for one of several record buffers sliced with the same
    /// parameters: `slot` names the buffer pair, so that its bind group is
    /// kept while the others are recorded.
    pub fn record_slot(
        &mut self,
        device: &wgpu::Device,
        pass: &mut helio_core::ComputeCmds<'_>,
        slot: usize,
        records: u32,
        draws: &wgpu::Buffer,
        sliced: &wgpu::Buffer,
    ) {
        if self.binds.len() <= slot {
            self.binds.resize_with(slot + 1, Default::default);
        }
        let group = self.binds[slot].get_or_create(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some("Mesh Feedback Draws"),
                layout: &self.pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: draws.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sliced.as_entire_binding(),
                    },
                ],
            },
        );
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(records.div_ceil(WORKGROUP), 1, 1);
    }
}

/// A buffer of `records` indirect draws `cs_slice` writes.
pub fn sliced_buffer(device: &wgpu::Device, records: u32) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mesh Feedback Draws"),
        size: DRAW_BYTES * u64::from(records.max(1).next_power_of_two()),
        usage: wgpu::BufferUsages::INDIRECT
            | wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Writes [`FEEDBACK_DRAWS`]: compute before the G-buffer's feedback pass.
pub struct FeedbackDrawsPass {
    decls: Vec<PortDecl>,
    ports: FeedbackDrawsPorts,
    program: SliceProgram,
    /// The sliced records, grown with the segments.
    sliced: wgpu::Buffer,
    /// This frame's output.
    out: Option<DrawSegments>,
}

impl FeedbackDrawsPass {
    pub fn new(device: &wgpu::Device) -> Self {
        let (decls, ports) = FeedbackDrawsPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            program: SliceProgram::new(device),
            sliced: sliced_buffer(device, 1),
            out: None,
        }
    }
}

impl RenderPass for FeedbackDrawsPass {
    fn name(&self) -> &'static str {
        "GBufferFeedbackDraws"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        if let Some(out) = &self.out {
            ports.publish(self.ports.out, out.clone());
        }
    }

    fn prepare(&mut self, ctx: &PrepareContext) -> HelioResult<()> {
        let segments = ctx.ports.value(self.ports.culled).segments.clone();
        let records = segments.records();
        if DRAW_BYTES * u64::from(records) > self.sliced.size() {
            self.sliced = sliced_buffer(ctx.device, records);
        }
        self.out = Some(DrawSegments {
            indirect: self.sliced.clone(),
            ..segments
        });
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let table = ctx.try_value(self.ports.table);
        if helio_mats::feedback::skips(None, table.as_deref()) {
            return Ok(());
        }
        let culled = ctx.value(self.ports.culled);
        let records = culled.segments.records();
        if records == 0 {
            return Ok(());
        }
        let slice = table.map(|table| table.feedback_slice).unwrap_or_default();
        self.program.write(ctx.queue, records, slice);
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh Feedback Draws"),
            timestamp_writes: None,
        });
        self.program.record(
            ctx.device,
            &mut pass,
            records,
            &culled.segments.indirect,
            &self.sliced,
        );
        Ok(())
    }
}

/// The offered sources' draws over this run's part of their instances: for each
/// source's indirect buffer, the sliced copy the feedback drawer draws instead.
/// Written while the graph records ([`ClassicFeedbackDrawsPass`]), read by the
/// drawer after it. Clones share them.
#[derive(Clone, Default)]
pub struct ClassicFeedbackDraws(Arc<Mutex<Vec<(wgpu::Buffer, wgpu::Buffer)>>>);

impl ClassicFeedbackDraws {
    /// The sliced copy of the records in `indirect`.
    pub fn sliced(&self, indirect: &wgpu::Buffer) -> Option<wgpu::Buffer> {
        self.0
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .find(|(source, _)| source == indirect)
            .map(|(_, sliced)| sliced.clone())
    }
}

/// [`ClassicFeedbackDraws`] of the frame.
pub const CLASSIC_FEEDBACK_DRAWS: Contract<Value<ClassicFeedbackDraws>> = Contract::value(
    "mesh_classic_feedback_draws",
    "helio.meshes.classic_feedback_draws",
);

/// The records `list`'s segments span.
fn records_of(list: &ClassicSourceBuffers) -> u32 {
    DrawSegments {
        indirect: list.indirect.clone(),
        counts: None,
        segments: list.segments.clone(),
        table: list.indirect.clone(),
    }
    .records()
}

/// Slices the records of the offered sources' lists, all with one run's part.
pub struct ClassicSlicer {
    program: SliceProgram,
    /// The sliced records, one buffer a list, grown with its segments.
    sliced: Vec<wgpu::Buffer>,
    out: ClassicFeedbackDraws,
}

impl ClassicSlicer {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            program: SliceProgram::new(device),
            sliced: Vec::new(),
            out: ClassicFeedbackDraws::default(),
        }
    }

    /// The copies of the last [`Self::record`].
    pub fn draws(&self) -> ClassicFeedbackDraws {
        self.out.clone()
    }

    /// Records the copy of every list's draws over `slice`'s part.
    pub fn record(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pass: &mut helio_core::ComputeCmds<'_>,
        lists: &[ClassicSourceBuffers],
        slice: helio_mats::feedback::FeedbackSlice,
    ) {
        let records: Vec<u32> = lists.iter().map(records_of).collect();
        // One write of the parameters serves every list: the shader also stops
        // at the end of the list's own buffers.
        self.program
            .write(queue, records.iter().copied().max().unwrap_or(0), slice);
        let mut pairs = Vec::with_capacity(lists.len());
        for (slot, (list, &records)) in lists.iter().zip(&records).enumerate() {
            if records == 0 {
                continue;
            }
            while self.sliced.len() <= slot {
                self.sliced.push(sliced_buffer(device, 1));
            }
            if DRAW_BYTES * u64::from(records) > self.sliced[slot].size() {
                self.sliced[slot] = sliced_buffer(device, records);
            }
            self.program.record_slot(
                device,
                pass,
                slot,
                records,
                &list.indirect,
                &self.sliced[slot],
            );
            pairs.push((list.indirect.clone(), self.sliced[slot].clone()));
        }
        *self.out.0.lock().unwrap_or_else(|p| p.into_inner()) = pairs;
    }
}

/// [`ClassicFeedbackDrawsPass`]'s ports.
#[derive(Clone, Copy)]
pub struct ClassicFeedbackDrawsPorts {
    table: Opt<Value<helio_mats::table::MaterialTable>>,
    out: Port<Value<ClassicFeedbackDraws>>,
}

impl Ports for ClassicFeedbackDrawsPorts {
    fn declare(io: &mut Io) -> Self {
        Self {
            table: io.maybe("material_textures", helio_mats::MATERIAL_TABLE),
            out: io.publish("mesh_classic_feedback_draws", CLASSIC_FEEDBACK_DRAWS),
        }
    }
}

/// Writes [`CLASSIC_FEEDBACK_DRAWS`]: compute before the offered instances'
/// feedback pass, and a member only while an offered source is live.
pub struct ClassicFeedbackDrawsPass {
    decls: Vec<PortDecl>,
    ports: ClassicFeedbackDrawsPorts,
    sources: ClassicSources,
    slicer: ClassicSlicer,
}

impl ClassicFeedbackDrawsPass {
    pub fn new(device: &wgpu::Device, sources: ClassicSources) -> Self {
        let (decls, ports) = ClassicFeedbackDrawsPorts::declared(Vec::new());
        Self {
            decls,
            ports,
            sources,
            slicer: ClassicSlicer::new(device),
        }
    }
}

impl RenderPass for ClassicFeedbackDrawsPass {
    fn name(&self) -> &'static str {
        "GBufferClassicFeedbackDraws"
    }

    fn ports(&self) -> &[PortDecl] {
        &self.decls
    }

    fn is_member(&mut self, _scene: &mut helio_core::SceneContent<'_>) -> bool {
        self.sources.any_live()
    }

    fn publish(&self, ports: &mut PassIo<'_>) {
        ports.publish(self.ports.out, self.slicer.draws());
    }

    fn prepare(&mut self, _ctx: &PrepareContext) -> HelioResult<()> {
        Ok(())
    }

    fn execute(&mut self, ctx: &mut PassContext) -> HelioResult<()> {
        let table = ctx.try_value(self.ports.table);
        if helio_mats::feedback::skips(None, table.as_deref()) {
            return Ok(());
        }
        let slice = table.map(|table| table.feedback_slice).unwrap_or_default();
        let lists: Vec<ClassicSourceBuffers> = self
            .sources
            .sources()
            .iter()
            .filter_map(|source| source.buffers())
            .collect();
        if lists.is_empty() {
            return Ok(());
        }
        let mut cmds = ctx.graphics_cmds();
        let mut pass = cmds.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Mesh Classic Feedback Draws"),
            timestamp_writes: None,
        });
        self.slicer
            .record(ctx.device, ctx.queue, &mut pass, &lists, slice);
        Ok(())
    }
}
