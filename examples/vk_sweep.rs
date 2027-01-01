//! Fast Vulkan shader micro-benchmark loader for sweeping SPIR-V variants from disk without rebuilding rustingstrata.
//! Usage:
//!   vk_sweep gemv <spv> <rows> <cols> <ty_bytes_per_blk> <blk_elems> <iters>
//!   vk_sweep moe  <spv> <rows> <cols> <ty_bytes_per_blk> <blk_elems> <k> <xg> <iters>
use ash::vk;
use std::ffi::CStr;
use std::time::Instant;

fn make_bytes(len: usize, seed: u64, blk_bytes: usize, scale_off: usize, is_mxfp4: bool) -> Vec<u8> {
    let mut s = seed;
    let mut out = vec![0u8; len];
    for c in out.chunks_mut(8) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let b = s.to_le_bytes();
        c.copy_from_slice(&b[..c.len()]);
    }
    if is_mxfp4 {
        for blk in out.chunks_exact_mut(17) { blk[0] = 124; }
    } else if blk_bytes >= 18 {
        for blk in out.chunks_exact_mut(blk_bytes) {
            blk[scale_off..scale_off + 2].copy_from_slice(&0x3000u16.to_le_bytes());
            if blk_bytes == 176 { blk[2..4].copy_from_slice(&0x2c00u16.to_le_bytes()); }
        }
    }
    out
}

struct VkCtx {
    _entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    mem: vk::PhysicalDeviceMemoryProperties,
    layout: vk::PipelineLayout,
    stats: bool,
}

impl VkCtx {
    fn new(stats: bool) -> Self {
        let entry = unsafe { ash::Entry::load().unwrap() };
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap() };
        let pd = unsafe { instance.enumerate_physical_devices().unwrap()[0] };
        let qfp = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let qf = qfp.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).unwrap() as u32;
        let dexts = unsafe { instance.enumerate_device_extension_properties(pd).unwrap() };
        let has = |n: &CStr| dexts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let mut exts = vec![];
        let no_rob = has(ash::ext::pipeline_robustness::NAME);
        if no_rob { exts.push(ash::ext::pipeline_robustness::NAME.as_ptr()); }
        let use_stats = stats && has(ash::khr::pipeline_executable_properties::NAME);
        if use_stats { exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr()); }
        let prio = [1.0];
        let qi = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio)];
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true).storage_buffer8_bit_access(true)
            .shader_int8(true).shader_float16(true).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .subgroup_size_control(true).compute_full_subgroups(true).shader_integer_dot_product(true);
        let mut frob = vk::PhysicalDevicePipelineRobustnessFeaturesEXT::default().pipeline_robustness(true);
        let mut fstats = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let mut f = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        f.features.shader_int16 = vk::TRUE;
        f.features.shader_int64 = vk::TRUE;
        let mut cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        if std::env::var_os("STRATA_SWEEP_INDEX_CM").is_some() {
            assert!(has(ash::khr::cooperative_matrix::NAME));
            exts.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            f = f.push_next(&mut cm);
        }
        if no_rob { f = f.push_next(&mut frob); }
        if use_stats { f = f.push_next(&mut fstats); }
        let dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi).enabled_extension_names(&exts).push_next(&mut f), None).unwrap() };
        let queue = unsafe { dev.get_device_queue(qf, 0) };
        let pool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None).unwrap() };
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None).unwrap() };
        Self { _entry: entry, instance, pd, dev, queue, pool, mem, layout, stats: use_stats }
    }
    fn alloc_host(&self, bytes: usize, init: Option<&[u8]>) -> (vk::Buffer, vk::DeviceMemory, u64, *mut u8) {
        let size = (bytes.max(16) + 255) & !255;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let buf = unsafe { self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size as u64).usage(usage), None).unwrap() };
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        let want = if std::env::var_os("SWEEP_DEV").is_some() {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        } else {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let idx = (0..self.mem.memory_type_count)
            .find(|&i| (req.memory_type_bits & (1 << i)) != 0 && self.mem.memory_types[i as usize].property_flags.contains(want))
            .or_else(|| (0..self.mem.memory_type_count).find(|&i| (req.memory_type_bits & (1 << i)) != 0 && self.mem.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)))
            .unwrap();
        let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mem = unsafe { self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(idx).push_next(&mut fl), None).unwrap() };
        unsafe { self.dev.bind_buffer_memory(buf, mem, 0).unwrap() };
        let is_hv = self.mem.memory_types[idx as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let ptr = if is_hv {
            let p = unsafe { self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *mut u8 };
            if let Some(d) = init { unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), p, d.len()); } }
            p
        } else {
            std::ptr::null_mut()
        };
        let addr = unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        (buf, mem, addr, ptr)
    }
    fn load_pipe(&self, path: &str, spec: &[u32]) -> vk::Pipeline {
        let code = std::fs::read(path).unwrap();
        let words = ash::util::read_spv(&mut std::io::Cursor::new(&code)).unwrap();
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).unwrap() };
        let n = spec.len() as u32;
        let entries: Vec<_> = (0..n).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4))
            .chain([vk::SpecializationMapEntry::default().constant_id(14).offset(4 * n).size(4),
                    vk::SpecializationMapEntry::default().constant_id(13).offset(4 * n + 4).size(4)]).collect();
        let data: Vec<u8> = spec.iter().chain([&0u32, &0u32]).flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")
            .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS).specialization_info(&si);
        let mut rob = vk::PipelineRobustnessCreateInfoEXT::default()
            .storage_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
            .uniform_buffers(vk::PipelineRobustnessBufferBehaviorEXT::DISABLED)
            .images(vk::PipelineRobustnessImageBehaviorEXT::DISABLED);
        let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)
            .flags(if self.stats { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() })
            .push_next(&mut rob);
        let p = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).unwrap()[0] };
        unsafe { self.dev.destroy_shader_module(m, None) };
        if self.stats {
            let pe = ash::khr::pipeline_executable_properties::Device::new(&self.instance, &self.dev);
            let s = unsafe { pe.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(p)).unwrap() };
            let line: Vec<String> = s.iter().filter(|x| matches!(x.name_as_c_str().ok().and_then(|c| c.to_str().ok()), Some("GPRs" | "Spills" | "Fills" | "Threads" | "Loops" | "IC" | "ALU" | "Instructions")))
                .map(|x| format!("{}={}", x.name_as_c_str().unwrap().to_str().unwrap(), unsafe { x.value.u64 })).collect();
            eprint!(" [{}]", line.join(" "));
        }
        p
    }
    fn run_timed(&self, pipe: vk::Pipeline, pc: &[u8], gx: u32, gy: u32, iters: usize, reps: usize) -> f64 {
        self.run_group(pipe, &[pc], gx, gy, iters, reps, false)
    }

    fn run_group(&self, pipe: vk::Pipeline, pcs: &[&[u8]], gx: u32, gy: u32, iters: usize, reps: usize, independent: bool) -> f64 {
        let cb = unsafe { self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).unwrap()[0] };
        let fence = unsafe { self.dev.create_fence(&vk::FenceCreateInfo::default(), None).unwrap() };
        let record = |n: usize| {
            unsafe {
                self.dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).unwrap();
                self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
                self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, pcs[0]);
                let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
                let nobar = std::env::var_os("STRATA_SWEEP_NOBAR").is_some();
                // `STRATA_SWEEP_BAR`: which barrier to time between the dispatches - 0 the backend's
                // COMPUTE_SHADER -> COMPUTE_SHADER one, 1 the same with BY_REGION, 2 dst SHADER_READ only,
                // 3 BOTTOM_OF_PIPE -> TOP_OF_PIPE with MEMORY access, 4 dst MEMORY_READ|MEMORY_WRITE, 5 two in a row.
                let bar: usize = std::env::var("STRATA_SWEEP_BAR").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
                let cs = vk::PipelineStageFlags::COMPUTE_SHADER;
                let mem = |src: vk::AccessFlags, dst: vk::AccessFlags| vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst);
                let bar_cmd = |cb: vk::CommandBuffer| {
                    let empty = vk::DependencyFlags::empty();
                    match bar {
                        1 => self.dev.cmd_pipeline_barrier(cb, cs, cs, vk::DependencyFlags::BY_REGION, &[mb], &[], &[]),
                        2 => self.dev.cmd_pipeline_barrier(cb, cs, cs, empty, &[mem(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::SHADER_READ)], &[], &[]),
                        3 => self.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, vk::PipelineStageFlags::TOP_OF_PIPE, empty,
                            &[mem(vk::AccessFlags::MEMORY_WRITE, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)], &[], &[]),
                        4 => self.dev.cmd_pipeline_barrier(cb, cs, cs, empty,
                            &[mem(vk::AccessFlags::SHADER_WRITE, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)], &[], &[]),
                        5 => { for _ in 0..2 { self.dev.cmd_pipeline_barrier(cb, cs, cs, empty, &[mb], &[], &[]) } }
                        _ => self.dev.cmd_pipeline_barrier(cb, cs, cs, empty, &[mb], &[], &[]),
                    }
                };
                for i in 0..n {
                    for (j, pc) in pcs.iter().enumerate() {
                        if pcs.len() > 1 {
                            self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, pc);
                        }
                        self.dev.cmd_dispatch(cb, gx, gy, 1);
                        if !independent && j + 1 < pcs.len() { bar_cmd(cb); }
                    }
                    if i + 1 < n && !nobar { bar_cmd(cb); }
                }
                self.dev.end_command_buffer(cb).unwrap();
            }
        };
        let submit = || {
            let si = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
            unsafe {
                self.dev.queue_submit(self.queue, &[si], fence).unwrap();
                self.dev.wait_for_fences(&[fence], true, u64::MAX).unwrap();
                self.dev.reset_fences(&[fence]).unwrap();
            }
        };
        record(2);
        submit();
        record(iters);
        let mut best = f64::MAX;
        for _ in 0..reps {
            let t0 = Instant::now();
            submit();
            best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
        }
        unsafe { self.dev.destroy_fence(fence, None); self.dev.free_command_buffers(self.pool, &[cb]); }
        best
    }
}

fn push_u64(v: &mut Vec<u8>, x: u64) { v.resize(v.len().next_multiple_of(8), 0); v.extend_from_slice(&x.to_le_bytes()); }
fn push_u32(v: &mut Vec<u8>, x: u32) { v.extend_from_slice(&x.to_le_bytes()); }
fn push_f32(v: &mut Vec<u8>, x: f32) { v.extend_from_slice(&x.to_le_bytes()); }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let stats = std::env::var_os("SWEEP_STATS").is_some();
    let ctx = VkCtx::new(stats);
    let mode = args[1].as_str();
    match mode {
        "nemo-ring" => {
            // Compare a mirrored draft cache to linear storage at the same
            // absolute RoPE positions. The linear oracle uses a single KV head.
            let end = 180000usize;
            let ring = 2048 + 16;
            let hd = 128;
            let input = |len: usize| {
                let (_, _, addr, ptr) = ctx.alloc_host(4 * len, None);
                assert!(!ptr.is_null());
                for (i, v) in unsafe { std::slice::from_raw_parts_mut(ptr.cast::<f32>(), len) }.iter_mut().enumerate() {
                    *v = 0.125 + (i % 59) as f32 * 0.03;
                }
                addr
            };
            let (k, v, norm) = (input(512 * hd), input(512 * hd), input(hd));
            let caches = |cap: usize| [ctx.alloc_host(8 * cap * hd, None), ctx.alloc_host(8 * cap * hd, None)];
            let small = caches(ring);
            let linear = caches(end);
            let pipe = ctx.load_pipe("src/vulkan/spv/dflash_qknorm_rope.spv", &[]);
            for pos in [2047, 2063, 4097, end - 16] {
                for (cap, cache) in [(ring, &small), (end, &linear)] {
                    for (start, count) in [(pos.saturating_sub(2048), pos.min(2048)), (pos, 16)] {
                        for i in (0..count).step_by(512) {
                            let mut pc = Vec::new();
                            for a in [0,k,v,0,norm,cache[0].2,cache[1].2] { push_u64(&mut pc, a); }
                            for n in [1,1,hd,start+i,1] { push_u32(&mut pc, n as u32); }
                            push_f32(&mut pc, 1e-5);
                            push_f32(&mut pc, 10000.0);
                            push_u32(&mut pc, cap as u32);
                            ctx.run_timed(pipe, &pc, 1, (count-i).min(512) as u32, 1, 1);
                        }
                    }
                }
                let base = pos.saturating_sub(2048);
                let bytes = (pos + 16 - base) * hd * 4;
                for j in 0..2 {
                    let got = unsafe { std::slice::from_raw_parts(small[j].3.add((base % ring)*hd*4), bytes) };
                    let want = unsafe { std::slice::from_raw_parts(linear[j].3.add(base*hd*4), bytes) };
                    assert!(got == want, "draft cache {j} mismatch at {pos}");
                }
                println!("draft cache exact at {pos} + 16");
            }
            unsafe { ctx.dev.destroy_pipeline(pipe, None); }
        }
        "nemo-sparse" => {
            // Time the three Vulkan dispatches separately, then check causal
            // selection (including ties) against the actual GPU score bits.
            let n: usize = args[2].parse().unwrap();
            let nt: usize = args[3].parse().unwrap();
            assert!((2048..=262144).contains(&n) && nt > 0 && nt <= 1024 && n >= 2048 + nt && n * nt <= 16 << 20);
            let mut props = vk::PhysicalDeviceVulkan11Properties::default();
            let mut device = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
            unsafe { ctx.instance.get_physical_device_properties2(ctx.pd, &mut device); }
            let limits = device.properties.limits;
            let subgroup_size = props.subgroup_size;
            let max_wg = limits.max_compute_work_group_invocations.min(limits.max_compute_work_group_size[0]);
            let smem = limits.max_compute_shared_memory_size;
            let smem_of = |name: &str| rusting_strata::vulkan::spv_smem::shared_bytes(name, &[], 0).unwrap_or(u32::MAX);
            if max_wg < 256 {
                println!("nemo-sparse: skipped (max workgroup size {max_wg} below 256-thread baseline kernels)");
                return;
            }
            let mut seed = 41u32;
            let mut input = |len: usize| {
                let (_, _, addr, ptr) = ctx.alloc_host(4 * len, None);
                assert!(!ptr.is_null());
                for v in unsafe { std::slice::from_raw_parts_mut(ptr.cast::<f32>(), len) } {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *v = seed as i32 as f32 / 2.15e9;
                }
                addr
            };
            let (_, _, scores, sp) = ctx.alloc_host(4 * nt * n, None);
            let (_, _, ids, ip) = ctx.alloc_host(4 * nt * 2048, None);
            assert!(!sp.is_null() && !ip.is_null());
            let run = |name: &str, addrs: &[u64], dims: &[usize], scale: Option<f32>, x: usize, y: usize| {
                let mut pc = Vec::new();
                for &a in addrs { push_u64(&mut pc, a); }
                for &d in dims { push_u32(&mut pc, d as u32); }
                if let Some(f) = scale { push_f32(&mut pc, f); }
                let path = if name.ends_with(".spv") { name.to_owned() } else { format!("src/vulkan/spv/{name}.spv") };
                let pipe = ctx.load_pipe(&path, &[]);
                let dt = ctx.run_timed(pipe, &pc, x as u32, y as u32, if nt > 16 { 2 } else { 6 }, 3);
                println!("{name}: {:.1} us", dt * 1e6);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            };
            let inputs = [input(nt*512), input(nt*4), input(n*128), scores];
            if std::env::var_os("STRATA_SWEEP_INDEX_CM").is_some() {
                assert!(subgroup_size == 32 && max_wg >= 512 && smem >= smem_of("nemo_scores_cm_f16"));
                let (_, _, keys, kp) = ctx.alloc_host(2*n*128, None);
                let keys16 = unsafe { std::slice::from_raw_parts_mut(kp.cast::<u16>(), n*128) };
                let mut seed = 113u32;
                for k in keys16 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *k = half::f16::from_f32(seed as i32 as f32 / 2.15e9).to_bits();
                }
                let mut reference = Vec::new();
                for (name, width, height) in [("nemo_scores_tile_q24_f16",32,24), ("nemo_scores_cm_f16",64,16)] {
                    unsafe { std::ptr::write_bytes(sp, 0xff, nt*n*4); }
                    run(name, &[inputs[0],inputs[1],keys,scores], &[nt,n], Some(512f32.sqrt().recip()), n.div_ceil(width), nt.div_ceil(height));
                    let mut selected = Vec::new();
                    for t in 0..nt {
                        let row = unsafe { std::slice::from_raw_parts(sp.cast::<u32>().add(t*n), n) };
                        let count = n-nt+t+1;
                        assert!(row[count..].iter().all(|&x| x == u32::MAX));
                        assert!(!row[..count].contains(&u32::MAX));
                        let mut order: Vec<_> = (0..count).collect();
                        order.select_nth_unstable_by_key(2047, |&j| (!row[j], j));
                        order[..2048].sort_unstable();
                        selected.extend(order[..2048].iter().map(|j| t*n+j));
                    }
                    if reference.is_empty() { reference = selected; }
                    else {
                        let hits = selected.iter().filter(|j| reference.binary_search(j).is_ok()).count();
                        println!("top-2048 overlap: {hits}/{}", reference.len());
                    }
                }
                return;
            }
            let mut reference = Vec::new();
            for name in args[4..].iter().map(String::as_str).chain(["nemo_scores"]) {
                unsafe { std::ptr::write_bytes(sp, 0xff, nt*n*4); }
                let mut spec = name.split(':');
                let path = spec.next().unwrap();
                let keys = spec.next().unwrap_or("8").parse::<usize>().unwrap();
                let queries = spec.next().unwrap_or("1").parse::<usize>().unwrap();
                run(path, &inputs, &[nt,n], Some(512f32.sqrt().recip()), n.div_ceil(keys), nt.div_ceil(queries));
                let current = unsafe { std::slice::from_raw_parts(sp.cast::<u32>(), nt*n) };
                if reference.is_empty() { reference.extend_from_slice(current); }
                else { assert!(reference == current, "different score bits for {name}"); }
            }
            if std::env::var_os("STRATA_SWEEP_SCORES_ONLY").is_some() { return; }
            if let Ok(pattern) = std::env::var("STRATA_SWEEP_TIES") {
                let data = unsafe { std::slice::from_raw_parts_mut(sp.cast::<u32>(), nt*n) };
                for (i, v) in data.iter_mut().enumerate() {
                    *v = match pattern.as_str() {
                        "equal" => 0,
                        "mixed" => if i % 127 == 0 { u32::MAX } else { *v & 15 },
                        // Bias every sampled key high to force an underfilled shortlist.
                        "under" => u32::from(i % n < 16 * 154 && i % n % 16 == 0) << 24,
                        // The shortlist fits, with a tie spanning the selection boundary.
                        "compact" => u32::from(i % n < 2500) << 24,
                        _ => panic!("expected equal, mixed, under or compact"),
                    };
                }
            }
            let mut expected = Vec::with_capacity(nt*2048);
            for t in 0..nt {
                let row = unsafe { std::slice::from_raw_parts(sp.cast::<u32>().add(t*n), n-nt+t+1) };
                let mut order: Vec<_> = (0..row.len() as u32).collect();
                order.select_nth_unstable_by_key(2047, |&j| (!row[j as usize], j));
                order[..2048].sort_unstable();
                expected.extend_from_slice(&order[..2048]);
            }
            let can_select = max_wg >= 256 && smem >= smem_of("nemo_select");
            let can_select_wide = subgroup_size == 32 && max_wg >= 1024 && smem >= smem_of("nemo_select_wide");
            let extra = std::env::var("STRATA_SWEEP_SELECT").ok().filter(|s| s == "nemo_select_bound");
            for name in ["nemo_select", "nemo_select_wide"].into_iter().chain(extra.as_deref()) {
                let (can, need_wg, need_sg, need_smem) = if name == "nemo_select" {
                    (can_select, 256, None, smem_of("nemo_select"))
                } else {
                    (can_select_wide && smem >= smem_of(name), 1024, Some(32), smem_of(name))
                };
                if !can {
                    let sg = need_sg.map_or(String::new(), |sg| format!("subgroup_size={sg}, "));
                    println!("{name}: skipped (needs {sg}workgroup>={need_wg}, shared memory>={need_smem}; have subgroup_size={subgroup_size}, workgroup={max_wg}, shared memory={smem})");
                    continue;
                }
                unsafe { std::ptr::write_bytes(ip, 0xff, nt*2048*4); }
                run(name, &[scores, ids], &[nt,n], None, nt, 1);
                let got = unsafe { std::slice::from_raw_parts(ip.cast::<u32>(), nt*2048) };
                assert!(got == expected, "causal top-k mismatch for {name}");
            }
            if nt > 16 && std::env::var_os("STRATA_SWEEP_ATTEND").is_none() { return; }
            let (q_a, k_a, v_a) = (input(nt*4096), input(n*256), input(n*256));
            let (_, _, o_old, o_old_p) = ctx.alloc_host(4*nt*4096, None);
            let (_, _, o_fast, o_fast_p) = ctx.alloc_host(4*nt*4096, None);
            let (_, _, o_new, o_new_p) = ctx.alloc_host(4*nt*4096, None);
            let attend = |name: &str, out: u64, gx: usize| {
                let mut pc = Vec::new();
                for &a in &[q_a, k_a, v_a, ids, out] { push_u64(&mut pc, a); }
                push_u32(&mut pc, (n - nt) as u32); push_u32(&mut pc, 16); push_f32(&mut pc, 1.0/16.0);
                let pipe = ctx.load_pipe(&format!("src/vulkan/spv/{name}.spv"), &[]);
                let dt = ctx.run_timed(pipe, &pc, gx as u32, nt as u32, if nt > 16 { 2 } else { 6 }, 3);
                println!("{name}: {:.1} us", dt * 1e6);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            };
            let smem_attend = smem_of("nemo_attend");
            let smem_fast = smem_of("nemo_attend_fast");
            let smem_attend2 = smem_of("nemo_attend2");
            let can_attend = max_wg >= 256 && smem >= smem_attend;
            let can_fast = max_wg >= 512 && smem >= smem_fast;
            let can_attend2 = max_wg >= 512 && subgroup_size == 32 && smem >= smem_attend2;
            if can_attend {
                attend("nemo_attend", o_old, 16);
                let old = unsafe { std::slice::from_raw_parts(o_old_p.cast::<f32>(), nt * 4096) };
                assert!(old.iter().all(|v| v.is_finite()), "nemo_attend non-finite attention output");
                if can_fast { attend("nemo_attend_fast", o_fast, 16); }
                if can_attend2 { attend("nemo_attend2", o_new, 8); }
                let check = |label: &str, ptr: *mut u8| {
                    let new = unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), nt * 4096) };
                    let mut max_abs = 0f32;
                    let mut bad = 0usize;
                    for (&a, &b) in old.iter().zip(new) {
                        assert!(a.is_finite() && b.is_finite(), "{label} non-finite attention output");
                        if a.to_bits() != b.to_bits() { bad += 1; }
                        max_abs = max_abs.max((a - b).abs());
                    }
                    assert!(max_abs.is_finite(), "{label} non-finite drift");
                    println!("{label} vs attend: {bad} differing floats, max abs {max_abs:e}");
                    assert!(max_abs < 1e-5, "{label} output drift {max_abs:e}");
                };
                if can_fast { check("attend_fast", o_fast_p); }
                else { println!("attend_fast vs attend: skipped (needs workgroup>=512 and shared memory>={smem_fast}; have workgroup={max_wg}, shared memory={smem})"); }
                if can_attend2 { check("attend2", o_new_p); }
                else {
                    let why = if max_wg < 512 { format!("workgroup {max_wg} below 512") }
                        else if subgroup_size != 32 { format!("subgroup size {subgroup_size} is not 32") }
                        else { format!("shared memory {smem} below {smem_attend2}") };
                    println!("attend2 vs attend: skipped ({why})");
                }
            } else {
                println!("nemo_attend and optimized sparse attention: skipped (needs workgroup>=256 and shared memory>={smem_attend}; have workgroup={max_wg}, shared memory={smem})");
                println!("attend_fast vs attend: skipped (baseline nemo_attend unavailable)");
                println!("attend2 vs attend: skipped (baseline nemo_attend unavailable)");
            }
            if std::env::var_os("STRATA_SWEEP_F16").is_some() {
                // Compare f32 and f16 cache kernels on identical f16-rounded values.
                let (_, _, ks32, ks32_p) = ctx.alloc_host(4*n*128, None);
                let (_, _, ks16, ks16_p) = ctx.alloc_host(2*n*128, None);
                let mut seed = 0x9e3779b9u32;
                for i in 0..n*128 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = half::f16::from_f32(seed as i32 as f32 / 2.15e9).to_f32();
                    unsafe { *ks32_p.cast::<f32>().add(i) = v; *ks16_p.cast::<u16>().add(i) = half::f16::from_f32(v).to_bits(); }
                }
                let (_, _, os32, os32_p) = ctx.alloc_host(4*nt*n, None);
                let (_, _, os16, os16_p) = ctx.alloc_host(4*nt*n, None);
                let score_run = |name: &str, k: u64, scores: u64| {
                    let mut pc = Vec::new();
                    for &a in &[inputs[0], inputs[1], k, scores] { push_u64(&mut pc, a); }
                    push_u32(&mut pc, nt as u32); push_u32(&mut pc, n as u32); push_f32(&mut pc, 512f32.sqrt().recip());
                    let pipe = ctx.load_pipe(&format!("src/vulkan/spv/{name}.spv"), &[]);
                    let dt = ctx.run_timed(pipe, &pc, n.div_ceil(32) as u32, nt.div_ceil(24) as u32, 3, 3);
                    println!("{name} f16-check: {:.1} us", dt * 1e6);
                    unsafe { ctx.dev.destroy_pipeline(pipe, None); }
                };
                score_run("nemo_scores_tile_q24", ks32, os32);
                score_run("nemo_scores_tile_q24_f16", ks16, os16);
                let a32 = unsafe { std::slice::from_raw_parts(os32_p.cast::<u32>(), nt*n) };
                let a16 = unsafe { std::slice::from_raw_parts(os16_p.cast::<u32>(), nt*n) };
                let mut diff = 0usize;
                for i in 0..nt*n { if a32[i] != a16[i] { diff += 1; } }
                println!("scores f16 vs f32: {diff} differing words");
                assert_eq!(diff, 0, "f16 scores differ");
                // Attend on identical f16-rounded K/V.
                let (_, _, qf, qf_p) = ctx.alloc_host(4*nt*4096, None);
                let (_, _, k32, k32_p) = ctx.alloc_host(4*n*256, None);
                let (_, _, v32, v32_p) = ctx.alloc_host(4*n*256, None);
                let (_, _, k16, k16_p) = ctx.alloc_host(2*n*256, None);
                let (_, _, v16, v16_p) = ctx.alloc_host(2*n*256, None);
                let mut seed = 0x1234567u32;
                for i in 0..nt*4096 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    unsafe { *qf_p.cast::<f32>().add(i) = seed as i32 as f32 / 2.15e9; }
                }
                for i in 0..n*256 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let x = half::f16::from_f32(seed as i32 as f32 / 2.15e9).to_f32();
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let y = half::f16::from_f32(seed as i32 as f32 / 2.15e9).to_f32();
                    unsafe {
                        *k32_p.cast::<f32>().add(i) = x; *v32_p.cast::<f32>().add(i) = y;
                        *k16_p.cast::<u16>().add(i) = half::f16::from_f32(x).to_bits();
                        *v16_p.cast::<u16>().add(i) = half::f16::from_f32(y).to_bits();
                    }
                }
                let (_, _, oa32, oa32_p) = ctx.alloc_host(4*nt*4096, None);
                let (_, _, oa16, oa16_p) = ctx.alloc_host(4*nt*4096, None);
                let two_head = max_wg >= 512 && subgroup_size == 32 && nt >= 7 && smem >= smem_of("nemo_attend2_f16");
                let (ka, va, name32, name16, gx) = if two_head {
                    (k32, v32, "nemo_attend2", "nemo_attend2_f16", 8)
                } else { (k32, v32, "nemo_attend_fast", "nemo_attend_fast_f16", 16) };
                let _ = (ka, va);
                let att = |name: &str, k: u64, v: u64, out: u64| {
                    let mut pc = Vec::new();
                    for &a in &[qf, k, v, ids, out] { push_u64(&mut pc, a); }
                    push_u32(&mut pc, (n - nt) as u32); push_u32(&mut pc, 16); push_f32(&mut pc, 1.0/16.0);
                    let pipe = ctx.load_pipe(&format!("src/vulkan/spv/{name}.spv"), &[]);
                    let dt = ctx.run_timed(pipe, &pc, gx as u32, nt as u32, 2, 3);
                    println!("{name} f16-check: {:.1} us", dt * 1e6);
                    unsafe { ctx.dev.destroy_pipeline(pipe, None); }
                };
                let smem_fast_f16 = smem_of("nemo_attend_fast_f16");
                let can_f16_attend = max_wg >= 512 && smem >= smem_fast_f16;
                if can_f16_attend {
                    if nt >= 7 && !two_head {
                        let why = if max_wg < 512 { format!("workgroup {max_wg} below 512") }
                            else if subgroup_size != 32 { format!("subgroup size {subgroup_size} is not 32") }
                            else { format!("shared memory {smem} below {}", smem_of("nemo_attend2_f16")) };
                        println!("nemo_attend2 f16 vs f32: skipped ({why}); using attend_fast f16");
                    }
                    if two_head { println!("nemo_attend_fast f16 vs f32: skipped (two-head attend2 selected for nt>=7)"); }
                    att(name32, k32, v32, oa32);
                    att(name16, k16, v16, oa16);
                    let b32 = unsafe { std::slice::from_raw_parts(oa32_p.cast::<f32>(), nt*4096) };
                    let b16 = unsafe { std::slice::from_raw_parts(oa16_p.cast::<f32>(), nt*4096) };
                    let mut bad = 0usize; let mut max_abs = 0f32;
                    for (&a, &b) in b32.iter().zip(b16) {
                        assert!(a.is_finite() && b.is_finite(), "non-finite f16 attention output");
                        if a.to_bits()!=b.to_bits() { bad+=1; }
                        max_abs = max_abs.max((a-b).abs());
                    }
                    assert!(max_abs.is_finite(), "non-finite f16 attention drift");
                    println!("attend f16 vs f32: {bad} differing floats, max abs {max_abs:e}");
                    assert!(max_abs < 1e-6, "f16 attend differs: {max_abs}");
                } else { println!("attend f16 vs f32: skipped (needs workgroup>=512 and shared memory>={smem_fast_f16}; have workgroup={max_wg}, shared memory={smem})"); }
                let _ = (qf_p, k32_p, v32_p, k16_p, v16_p, oa32_p, oa16_p, ks32_p, ks16_p, os32, os16);
            }
        }
        "nemo-attn" => {
            // nemo-attn target|draft start nt window(0=full) iters spv:groups_x ...
            assert!(matches!(args[2].as_str(), "draft" | "target"));
            let draft = args[2] == "draft";
            let start: usize = args[3].parse().unwrap();
            let nt: usize = args[4].parse().unwrap();
            let win: usize = args[5].parse().unwrap();
            let iters: usize = args[6].parse().unwrap();
            let (nh, nkv, hd) = if draft { (24, 8, 128) } else { (16, 1, 256) };
            assert!(nt > 0 && start + nt <= 2048);
            let len = nt * nh * hd;
            let mut seed = 41u32;
            let mut input = |n: usize, kv: bool| {
                let mut bytes = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let x = (seed as i32 as f32) / 1e9;
                    // nemo_kv.comp rounds target K/V to half before storing them as f32.
                    let x = if kv && !draft { half::f16::from_f32(x).to_f32() } else { x };
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                ctx.alloc_host(bytes.len(), Some(&bytes)).2
            };
            let mut pc = Vec::new();
            for n in [len, (start + nt) * nkv * hd, (start + nt) * nkv * hd] {
                let kv = !pc.is_empty();
                push_u64(&mut pc, input(n, kv));
            }
            let (_, _, out, ptr) = ctx.alloc_host(len * 4, None);
            let (_, _, half, hp) = ctx.alloc_host(len * 2, None);
            assert!(!ptr.is_null() && !hp.is_null());
            push_u64(&mut pc, out);
            if draft {
                for n in [nh, nkv, hd, start, nt, win, usize::from(win > 0)] { push_u32(&mut pc, n as u32); }
            } else {
                for n in [start, nh, hd] { push_u32(&mut pc, n as u32); }
            }
            push_f32(&mut pc, (hd as f32).sqrt().recip());
            if draft { push_u64(&mut pc, half); }
            let mut reference = Vec::new();
            for spec in &args[7..] {
                let (path, gx) = spec.rsplit_once(':').unwrap();
                unsafe {
                    std::ptr::write_bytes(ptr, 0xff, len * 4);
                    std::ptr::write_bytes(hp, 0xff, len * 2);
                }
                let pipe = ctx.load_pipe(path, &[]);
                let dt = ctx.run_timed(pipe, &pc, gx.parse().unwrap(), nt as u32, iters, 3);
                let out = unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), len) };
                assert!(out.iter().all(|v| v.is_finite()));
                let mut bits: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
                if draft {
                    let h = unsafe { std::slice::from_raw_parts(hp.cast::<u16>(), len) };
                    assert!(h.iter().all(|&x| half::f16::from_bits(x).is_finite()));
                    bits.extend(h.iter().map(|&v| u32::from(v)));
                }
                if reference.is_empty() { reference = bits.clone(); }
                let errors = bits.iter().zip(&reference).filter(|(x,y)| x != y).count();
                println!("{spec} {:.1} us, {errors} mismatches", dt * 1e6);
                assert_eq!(errors, 0);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "gemv" => {
            // gemv <rows> <cols> <blk_bytes> <blk_elems> <scale_off> <iters> <spv:rpw>...
            let rows: usize = args[2].parse().unwrap();
            let cols: usize = args[3].parse().unwrap();
            let bb: usize = args[4].parse().unwrap();
            let be: usize = args[5].parse().unwrap();
            let so: usize = args[6].parse().unwrap();
            let iters: usize = args[7].parse().unwrap();
            let rb = (cols / be) * bb;
            let wb = rb * rows;
            let wdata = make_bytes(wb, 12345, bb, so, false);
            let xdata: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let (_, _, wa, _) = ctx.alloc_host(wb, Some(&wdata));
            let (_, _, xa, _) = ctx.alloc_host(cols * 4, Some(unsafe { std::slice::from_raw_parts(xdata.as_ptr().cast(), cols * 4) }));
            let (_, _, ya, yp) = ctx.alloc_host(rows * 4, None);
            let mut pc = vec![];
            push_u64(&mut pc, wa); push_u64(&mut pc, xa); push_u64(&mut pc, ya);
            push_u32(&mut pc, rows as u32); push_u32(&mut pc, cols as u32); push_f32(&mut pc, 1.0); push_f32(&mut pc, 0.0);
            for spec in &args[8..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let rpw: u32 = it.next().unwrap().parse().unwrap();
                let label = it.next().unwrap_or(spv);
                let pipe = ctx.load_pipe(spv, &[]);
                let dt = ctx.run_timed(pipe, &pc, (rows as u32).div_ceil(rpw), 1, iters, 3);
                let sum: f64 = if yp.is_null() { 0.0 } else {
                    let y = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), rows) };
                    y.iter().map(|&v| v as f64).sum()
                };
                println!("{label:28} {:6.1} us ({:5.1} GB/s) sum={sum:.3}", dt * 1e6, wb as f64 / dt / 1e9);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "verify4" => {
            // Width-four independent Q6 projections. Stream a bank larger than cache,
            // sharing activations but using disjoint weights and outputs per projection.
            // verify4 <rows> <cols> <bank size> <iterations>
            let [rows, cols, count, iters] = std::array::from_fn(|i| args[i + 2].parse::<usize>().unwrap());
            assert!(rows > 0 && rows % 16 == 0 && cols > 0 && cols % 256 == 0 && count >= 2 && iters > 0);
            assert!(std::env::var_os("STRATA_SWEEP_NOBAR").is_none());
            let blocks = rows * (cols / 256);
            let stride = blocks * 210;
            let mut weights = make_bytes(stride * count, 999, 0, 0, false);
            for matrix in weights.chunks_exact_mut(stride) {
                for scale in matrix[208 * blocks..].chunks_exact_mut(2) {
                    scale.copy_from_slice(&0x3000u16.to_le_bytes());
                }
            }
            let wa = ctx.alloc_host(weights.len(), Some(&weights)).2;
            drop(weights);
            let x: Vec<u8> = (0..4 * cols).flat_map(|i|
                half::f16::from_f32(((i % 17) as f32 - 8.0) / 16.0).to_le_bytes()).collect();
            let xa = ctx.alloc_host(x.len(), Some(&x)).2;
            let len = count * 4 * rows;
            let (_, _, ya, yp) = ctx.alloc_host(len * 4, None);
            assert!(!yp.is_null());
            let pcs: Vec<_> = (0..count).map(|i| {
                let mut pc = Vec::new();
                push_u64(&mut pc, wa + (i * stride) as u64);
                push_u64(&mut pc, xa);
                push_u64(&mut pc, ya + (i * rows * 16) as u64);
                for dim in [rows, cols, cols, rows, 4] { push_u32(&mut pc, dim as u32); }
                push_f32(&mut pc, 1.0);
                pc
            }).collect();
            let refs: Vec<_> = pcs.iter().map(Vec::as_slice).collect();
            let pipe = ctx.load_pipe("src/vulkan/spv/gemvn_q6k_f16_m4_soa.spv", &[]);
            let mut reference = Vec::new();
            for independent in [false, true, true, false] {
                unsafe { std::ptr::write_bytes(yp.cast::<u8>(), 0xff, len * 4); }
                let dt = ctx.run_group(pipe, &refs, (rows / 16) as u32, 1, iters, 3, independent);
                let out = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), len) };
                assert!(out.iter().all(|v| v.is_finite()));
                if reference.is_empty() {
                    reference.extend(out.iter().map(|v| v.to_bits()));
                } else {
                    assert!(out.iter().map(|v| v.to_bits()).eq(reference.iter().copied()));
                }
                println!("independent={independent} bank={:.3} ms {:.1} GB/s checked={len}",
                    dt * 1e3, (stride * count) as f64 / dt / 1e9);
            }
            unsafe { ctx.dev.destroy_pipeline(pipe, None); }
        }
        "gemvn" => {
            // gemvn <rows> <cols> <blk_bytes> <blk_elems> <nt> <iters> <f16x> <spv:rpw[:label]>...
            // SoA weight layout of gemvn_f_soa.comp (Q6_K: N*210, Q8_0: N*34 bytes, N = rows * cols/blk_elems);
            // random bytes, since this measures the memory traffic and ALU of one nt-row pass.
            let rows: usize = args[2].parse().unwrap();
            let cols: usize = args[3].parse().unwrap();
            let bb: usize = args[4].parse().unwrap();
            let be: usize = args[5].parse().unwrap();
            let nt: usize = args[6].parse().unwrap();
            let iters: usize = args[7].parse().unwrap();
            let f16x: bool = args[8].parse::<usize>().unwrap() != 0;
            let wb = rows * (cols / be) * bb;
            let mut wdata = make_bytes(wb, 999, bb, 0, bb == 17);
            // SoA Q6_K and Q8_0 store all fp16 scales together at the end.
            if matches!((bb, be), (210, 256) | (34, 32)) {
                let scales = 2 * rows * (cols / be);
                for d in wdata[wb - scales..].chunks_exact_mut(2) {
                    d.copy_from_slice(&0x3000u16.to_le_bytes());
                }
            }
            let (_, _, wa, _) = ctx.alloc_host(wb, Some(&wdata));
            // Exact in both precisions so the checksums can be compared.
            let xdata: Vec<f32> = (0..nt * cols).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
            let xb = if f16x {
                let data: Vec<u8> = xdata.iter().flat_map(|&x| half::f16::from_f32(x).to_le_bytes()).collect();
                ctx.alloc_host(data.len(), Some(&data)).2
            } else {
                ctx.alloc_host(nt * cols * 4, Some(unsafe { std::slice::from_raw_parts(xdata.as_ptr().cast(), nt * cols * 4) })).2
            };
            let (_, _, ya, yp) = ctx.alloc_host(nt * rows * 4, None);
            let mut pc = vec![];
            push_u64(&mut pc, wa); push_u64(&mut pc, xb); push_u64(&mut pc, ya);
            push_u32(&mut pc, rows as u32); push_u32(&mut pc, cols as u32);
            push_u32(&mut pc, cols as u32); push_u32(&mut pc, rows as u32); push_u32(&mut pc, nt as u32);
            push_f32(&mut pc, 1.0);
            // Check every element against the first pipeline outside the timed section.
            let check = std::env::var("STRATA_SWEEP_EXACT").as_deref() == Ok("1");
            let mut reference = Vec::new();
            for spec in &args[9..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let rpw: u32 = it.next().unwrap().parse().unwrap();
                let label = it.next().unwrap_or(spv);
                if check {
                    assert!(!yp.is_null());
                    unsafe { std::ptr::write_bytes(yp.cast::<u8>(), 0xff, nt * rows * 4); }
                }
                let pipe = ctx.load_pipe(spv, &[]);
                let dt = ctx.run_timed(pipe, &pc, (rows as u32).div_ceil(rpw), 1, iters, 3);
                let sum: f64 = if yp.is_null() { 0.0 } else {
                    let y = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), nt * rows) };
                    if check {
                        assert!(y.iter().all(|v| v.is_finite()));
                        if reference.is_empty() {
                            reference.extend(y.iter().map(|v| v.to_bits()));
                        } else {
                            assert!(y.iter().map(|v| v.to_bits()).eq(reference.iter().copied()),
                                "output differs from reference for {label}");
                        }
                    }
                    y.iter().map(|&v| v as f64).sum()
                };
                println!("{label:32} {:6.1} us ({:5.1} GB/s w) sum={sum:.3}", dt * 1e6, wb as f64 / dt / 1e9);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "gemvq" => {
            // gemvq <rows> <cols> <blk_bytes> <blk_elems> <nt> <iters> <spv:split[:label]>...
            // The pre-quantized-activation path (gemv_q.comp): int8 x rows + f32 scales per 32 behind them.
            let rows: usize = args[2].parse().unwrap();
            let cols: usize = args[3].parse().unwrap();
            let bb: usize = args[4].parse().unwrap();
            let be: usize = args[5].parse().unwrap();
            let nt: usize = args[6].parse().unwrap();
            let iters: usize = args[7].parse().unwrap();
            let rb = (cols / be) * bb;
            let wb = rb * rows;
            let wdata = make_bytes(wb, 777, bb, if bb == 210 { 208 } else { 0 }, bb == 17);
            let (_, _, wa, _) = ctx.alloc_host(wb, Some(&wdata));
            let xqlen = nt * (cols + (cols / 32) * 4);
            let xqdata = vec![1u8; xqlen];
            let (_, _, xqa, _) = ctx.alloc_host(xqlen, Some(&xqdata));
            let (_, _, ya, yp) = ctx.alloc_host(nt * rows * 4, None);
            let mut pc = vec![];
            push_u64(&mut pc, wa); push_u64(&mut pc, xqa); push_u64(&mut pc, ya);
            push_u64(&mut pc, 0); push_u64(&mut pc, 0); push_u64(&mut pc, 0);
            push_u32(&mut pc, rows as u32); push_u32(&mut pc, rows as u32); push_u32(&mut pc, 0);
            push_u32(&mut pc, cols as u32); push_f32(&mut pc, 1.0); push_f32(&mut pc, 0.0);
            let (tab, _) = rusting_strata::vulkan::iq_tables();
            let (_, _, taba, _) = ctx.alloc_host(tab.len(), Some(&tab));
            let (tab_lo, tab_hi) = (taba as u32, (taba >> 32) as u32);
            for spec in &args[8..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let split: u32 = it.next().unwrap().parse().unwrap();
                let label = it.next().unwrap_or(spv);
                let pipe = ctx.load_pipe(spv, &[0, 0, 0, tab_lo, tab_hi, nt as u32, split]);
                let dt = ctx.run_timed(pipe, &pc, (rows as u32).div_ceil(8 / split), 1, iters, 3);
                let sum: f64 = if yp.is_null() { 0.0 } else {
                    let y = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), rows) };
                    y.iter().map(|&v| v as f64).sum()
                };
                println!("{label:32} {:6.1} us ({:5.1} GB/s w) sum={sum:.3}", dt * 1e6, wb as f64 / dt / 1e9);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "rb" => {
            // rb <n> <nt> <iters> <spv:label>...  Times nemo_read_batch (grid [1, nt, 1]) with a barrier per dispatch,
            // the way the model runs it: the push constants are x, w (3 floats), norm, o, n, eps.
            let n: usize = args[2].parse().unwrap();
            let nt: usize = args[3].parse().unwrap();
            let iters: usize = args[4].parse().unwrap();
            let x: Vec<f32> = (0..nt * 3 * n).map(|i| ((i as f32 * 0.7).sin()) * (1.0 + (i % 13) as f32 * 0.1)).collect();
            let w = [0.5f32, 0.25, 0.125];
            let norm: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32 * 0.01).cos() * 0.5).collect();
            let (_, _, xa, _) = ctx.alloc_host(nt * 3 * n * 4, Some(unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), nt * 3 * n * 4) }));
            let (_, _, wa, _) = ctx.alloc_host(12, Some(unsafe { std::slice::from_raw_parts(w.as_ptr().cast(), 12) }));
            let (_, _, na, _) = ctx.alloc_host(n * 4, Some(unsafe { std::slice::from_raw_parts(norm.as_ptr().cast(), n * 4) }));
            let (_, _, oa, _) = ctx.alloc_host(nt * n * 4, None);
            let mut pc = vec![];
            push_u64(&mut pc, xa); push_u64(&mut pc, wa); push_u64(&mut pc, na); push_u64(&mut pc, oa);
            push_u32(&mut pc, n as u32); push_f32(&mut pc, 1e-5);
            for spec in &args[5..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let label = it.next().unwrap_or(spv);
                let pipe = ctx.load_pipe(spv, &[]);
                let dt = ctx.run_timed(pipe, &pc, 1, nt as u32, iters, 3);
                println!("{label:24} {:7.2} us/dispatch", dt * 1e6);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "moe" => {
            // moe <rows> <cols> <blk_bytes> <blk_elems> <k> <xg> <n_exp> <iters> <spv:rpw[:label]>...
            let rows: usize = args[2].parse().unwrap();
            let cols: usize = args[3].parse().unwrap();
            let bb: usize = args[4].parse().unwrap();
            let be: usize = args[5].parse().unwrap();
            let k: usize = args[6].parse().unwrap();
            let xg: usize = args[7].parse().unwrap();
            let n_exp: usize = args[8].parse().unwrap();
            let iters: usize = args[9].parse().unwrap();
            let ebytes = (cols / be) * bb * rows;
            let total = ebytes * n_exp;
            let mut wdata = make_bytes(total, 54321, bb, 0, bb == 17);
            if bb == 17 && std::env::var_os("STRATA_SWEEP_SOA").is_some() {
                for expert in wdata.chunks_exact_mut(ebytes) {
                    expert[ebytes / 17 * 16..].fill(124);
                }
            }
            if matches!((bb, be), (110, 256) | (98, 256)) {
                let nb = (cols / be) * rows;
                for e in 0..n_exp {
                    let end = (e + 1) * ebytes;
                    for d in wdata[end - 2 * nb..end].chunks_exact_mut(2) { d[0] = 0; d[1] = 0x3c; }
                }
            }
            let ids: Vec<i32> = (0..k).map(|i| ((i * 7 + 3) % n_exp) as i32).collect();
            let ntok = k / xg;
            let xdata: Vec<f32> = (0..ntok * cols).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
            let (_, _, wa, _) = ctx.alloc_host(total, Some(&wdata));
            let (_, _, idsa, _) = ctx.alloc_host(k * 4, Some(unsafe { std::slice::from_raw_parts(ids.as_ptr().cast(), k * 4) }));
            let (_, _, xa, _) = ctx.alloc_host(ntok * cols * 4, Some(unsafe { std::slice::from_raw_parts(xdata.as_ptr().cast(), ntok * cols * 4) }));
            let (_, _, ya, yp) = ctx.alloc_host(k * rows * 4, None);
            let mut pc = vec![];
            push_u64(&mut pc, wa); push_u64(&mut pc, idsa); push_u64(&mut pc, xa); push_u64(&mut pc, ya);
            push_u64(&mut pc, ebytes as u64);
            push_u32(&mut pc, rows as u32); push_u32(&mut pc, cols as u32); push_u32(&mut pc, xg as u32); push_f32(&mut pc, 0.0);
            let (tab, _) = rusting_strata::vulkan::iq_tables();
            let (_, _, taba, _) = ctx.alloc_host(tab.len(), Some(&tab));
            let (tab_lo, tab_hi) = (taba as u32, (taba >> 32) as u32);
            let active = (ebytes * k) as f64;
            let check = std::env::var("STRATA_SWEEP_EXACT").as_deref() == Ok("1");
            let mut reference: Vec<u32> = Vec::new();
            for spec in &args[10..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let rpw: u32 = it.next().unwrap().parse().unwrap();
                let label = it.next().unwrap_or(spv);
                if check { unsafe { std::ptr::write_bytes(yp, 0xff, k * rows * 4); } }
                let pipe = ctx.load_pipe(spv, &[0, 0, 0, tab_lo, tab_hi]);
                let dt = ctx.run_timed(pipe, &pc, (rows as u32).div_ceil(rpw), k as u32, iters, 3);
                let y = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), k * rows) };
                if check {
                    if reference.is_empty() { reference.extend(y.iter().map(|v| v.to_bits())); }
                    else { assert!(y.iter().map(|v| v.to_bits()).eq(reference.iter().copied()), "output differs for {label}"); }
                }
                let sum: f64 = y.iter().map(|&v| v as f64).sum();
                println!("{label:28} {:6.1} us ({:5.1} GB/s) sum={sum:.3}", dt * 1e6, active / dt / 1e9);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "scan" => {
            // scan <nt> <iters> <spv:gy[:label]>...
            let nt: usize = args[2].parse().unwrap();
            let iters: usize = args[3].parse().unwrap();
            let (h, dk, dv, r) = (24usize, 128usize, 64usize, 3usize);
            let ch = h * (dk + r * (dk + dv));
            let f32_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
            let mixed: Vec<f32> = (0..nt * ch).map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.002).collect();
            let al = vec![-0.5f32; nt * h];
            let be = vec![0.1f32; nt * r * h];
            let gt = vec![0.2f32; nt * h * dv];
            let dtb = vec![-1.0f32; h];
            let a = vec![1.0f32; h];
            let (_, _, ma, _) = ctx.alloc_host(mixed.len() * 4, Some(f32_bytes(&mixed)));
            let (_, _, ala, _) = ctx.alloc_host(al.len() * 4, Some(f32_bytes(&al)));
            let (_, _, bea, _) = ctx.alloc_host(be.len() * 4, Some(f32_bytes(&be)));
            let (_, _, gta, _) = ctx.alloc_host(gt.len() * 4, Some(f32_bytes(&gt)));
            let (_, _, dtba, _) = ctx.alloc_host(dtb.len() * 4, Some(f32_bytes(&dtb)));
            let (_, _, aa, _) = ctx.alloc_host(a.len() * 4, Some(f32_bytes(&a)));
            let (_, _, sa, sp) = ctx.alloc_host(h * dv * dk * 4, None);
            let (_, _, oa, op) = ctx.alloc_host(nt * h * dv * 4, None);
            let mut pc = vec![];
            for ptr in [ma, ala, bea, gta, dtba, aa, sa, oa] { push_u64(&mut pc, ptr); }
            push_u32(&mut pc, h as u32); push_u32(&mut pc, dv as u32); push_u32(&mut pc, nt as u32); push_u32(&mut pc, ch as u32);
            push_f32(&mut pc, 1.0 / (dk as f32).sqrt()); push_f32(&mut pc, -10.0); push_u32(&mut pc, 0);
            for spec in &args[4..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let gy: u32 = it.next().unwrap().parse().unwrap();
                let label = it.next().unwrap_or(spv);
                unsafe { std::ptr::write_bytes(sp, 0, h * dv * dk * 4); }
                let pipe = ctx.load_pipe(spv, &[]);
                let dt = ctx.run_timed(pipe, &pc, h as u32, gy, iters, 4);
                let out = unsafe { std::slice::from_raw_parts(op.cast::<f32>(), nt * h * dv) };
                let sum: f64 = out.iter().map(|&v| v as f64).sum();
                println!("{label:28} {:6.2} ms (x32 = {:5.1} ms) sum={sum:.4}", dt * 1e3, dt * 32.0 * 1e3);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "gmoe" => {
            // gmoe <rows> <cols> <bb> <be> <n_exp> <uses> <bm> <iters> <spv:rpw[:label]>...
            // When rpw == 0, uses coopmat grid [rows.div_ceil(128), n_tiles]; else [rows.div_ceil(rpw), n_tiles].
            let rows: usize = args[2].parse().unwrap();
            let cols: usize = args[3].parse().unwrap();
            let bb: usize = args[4].parse().unwrap();
            let be: usize = args[5].parse().unwrap();
            let n_exp: usize = args[6].parse().unwrap();
            let uses: usize = args[7].parse().unwrap();
            let bm: usize = args[8].parse().unwrap();
            let iters: usize = args[9].parse().unwrap();
            let ebytes = (cols / be) * bb * rows;
            let total = ebytes * n_exp;
            let wdata = make_bytes(total, 99991, bb, 0, bb == 17);
            let nt = 512usize;
            let xdata = vec![0.1f32; nt * cols];
            let (_, _, wa, _) = ctx.alloc_host(total, Some(&wdata));
            let (_, _, xa, _) = ctx.alloc_host(nt * cols * 4, Some(unsafe { std::slice::from_raw_parts(xdata.as_ptr().cast(), nt * cols * 4) }));
            let mut tiles = Vec::<u64>::new();
            let mut xrow = Vec::<i32>::new();
            for e in 0..n_exp {
                let m0 = xrow.len();
                for at in (0..uses).step_by(bm) {
                    tiles.push(wa + (e * ebytes) as u64);
                    tiles.push((m0 + at) as u64 | (bm.min(uses - at) as u64) << 32);
                }
                for u in 0..uses { xrow.push(((e * 13 + u * 7) % nt) as i32); }
            }
            let n_tiles = tiles.len() / 2;
            let (_, _, ta, _) = ctx.alloc_host(tiles.len() * 8, Some(unsafe { std::slice::from_raw_parts(tiles.as_ptr().cast(), tiles.len() * 8) }));
            let (_, _, ra, _) = ctx.alloc_host(xrow.len() * 4, Some(unsafe { std::slice::from_raw_parts(xrow.as_ptr().cast(), xrow.len() * 4) }));
            let (_, _, ya, yp) = ctx.alloc_host(xrow.len() * rows * 4, None);
            let (tab, _) = rusting_strata::vulkan::iq_tables();
            let (_, _, taba, _) = ctx.alloc_host(tab.len(), Some(&tab));
            let (tab_lo, tab_hi) = (taba as u32, (taba >> 32) as u32);
            let mut pc = vec![];
            push_u64(&mut pc, ta); push_u64(&mut pc, 0); push_u64(&mut pc, xa); push_u64(&mut pc, ra); push_u64(&mut pc, ya);
            push_u32(&mut pc, nt as u32); push_u32(&mut pc, cols as u32); push_u32(&mut pc, rows as u32);
            push_u32(&mut pc, rows as u32); push_u32(&mut pc, (cols / 32) as u32); push_u32(&mut pc, 0); push_f32(&mut pc, 1.0);
            let flops = 2.0 * rows as f64 * cols as f64 * (n_exp * uses) as f64;
            for spec in &args[10..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let rpw: usize = it.next().unwrap().parse().unwrap();
                let label = it.next().unwrap_or(spv);
                let gx = rows.div_ceil(if rpw == 0 { 128 } else { rpw }) as u32;
                let pipe = ctx.load_pipe(spv, &[0, 0, 0, tab_lo, tab_hi]);
                let dt = ctx.run_timed(pipe, &pc, gx, n_tiles as u32, iters, 4);
                let y = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), xrow.len() * rows) };
                let sum: f64 = y.iter().map(|&v| v as f64).sum();
                println!("{label:28} {:6.2} ms ({:5.2} TFLOPS, {:5.1} GB/s w) sum={sum:.2}", dt * 1e3, flops / dt / 1e12, total as f64 / dt / 1e9);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "gdense" => {
            // gdense <rows> <cols> <bb> <be> <nt> <iters> <spv:bm_n:bm_m[:label]>...
            // bm_n = output row tile (128 default), bm_m = position tile (64 default). nk = cols / bm_k (64 if bm_m==64 else 32).
            let rows: usize = args[2].parse().unwrap();
            let cols: usize = args[3].parse().unwrap();
            let bb: usize = args[4].parse().unwrap();
            let be: usize = args[5].parse().unwrap();
            let nt: usize = args[6].parse().unwrap();
            let iters: usize = args[7].parse().unwrap();
            let rb = (cols / be) * bb;
            let total = rb * rows;
            let wdata = make_bytes(total, 31415, bb, if bb == 210 { 208 } else { 0 }, bb == 17);
            let xdata = vec![0.1f32; nt * cols];
            let (_, _, wa, _) = ctx.alloc_host(total, Some(&wdata));
            let (_, _, xa, _) = ctx.alloc_host(nt * cols * 4, Some(unsafe { std::slice::from_raw_parts(xdata.as_ptr().cast(), nt * cols * 4) }));
            let (_, _, ya, yp) = ctx.alloc_host(nt * rows * 4, None);
            let (tab, _) = rusting_strata::vulkan::iq_tables();
            let (_, _, taba, _) = ctx.alloc_host(tab.len(), Some(&tab));
            let (tab_lo, tab_hi) = (taba as u32, (taba >> 32) as u32);
            let flops = 2.0 * rows as f64 * cols as f64 * nt as f64;
            for spec in &args[8..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let bm_n: usize = it.next().unwrap().parse().unwrap();
                let bm_m: usize = it.next().unwrap().parse().unwrap();
                let third = it.next();
                let (bk, label) = match third.and_then(|s| s.parse::<usize>().ok()) {
                    Some(k) => (k, it.next().unwrap_or(spv)),
                    None => (if bm_m >= 64 { 64 } else { 32 }, third.unwrap_or(spv)),
                };
                let mut pc = vec![];
                push_u64(&mut pc, 0); push_u64(&mut pc, wa); push_u64(&mut pc, xa); push_u64(&mut pc, 0); push_u64(&mut pc, ya);
                push_u32(&mut pc, nt as u32); push_u32(&mut pc, cols as u32); push_u32(&mut pc, rows as u32);
                push_u32(&mut pc, rows as u32); push_u32(&mut pc, (cols / bk) as u32); push_u32(&mut pc, 0); push_f32(&mut pc, 1.0);
                let gx = rows.div_ceil(bm_n) as u32;
                let gy = nt.div_ceil(bm_m) as u32;
                let pipe = ctx.load_pipe(spv, &[0, 0, 0, tab_lo, tab_hi]);
                let dt = ctx.run_timed(pipe, &pc, gx, gy, iters, 4);
                let y = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), nt * rows) };
                let sum: f64 = y.iter().map(|&v| v as f64).sum();
                println!("{label:28} g{:<4} {:6.2} ms ({:5.2} TFLOPS, {:5.1} GB/s w) sum={sum:.2}", gx * gy, dt * 1e3, flops / dt / 1e12, total as f64 / dt / 1e9);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        "gemvn" => {
            // gemvn <rows> <cols> <blk_bytes> <blk_elems> <scale_off> <nt> <iters> <spv:rpw[:label]>...
            let rows: usize = args[2].parse().unwrap();
            let cols: usize = args[3].parse().unwrap();
            let bb: usize = args[4].parse().unwrap();
            let be: usize = args[5].parse().unwrap();
            let so: usize = args[6].parse().unwrap();
            let nt: usize = args[7].parse().unwrap();
            let iters: usize = args[8].parse().unwrap();
            let rb = (cols / be) * bb;
            let wb = rb * rows;
            let wdata = make_bytes(wb, 12345, bb, so, false);
            let xdata: Vec<f32> = (0..nt * cols).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
            let (_, _, wa, _) = ctx.alloc_host(wb, Some(&wdata));
            let (_, _, xa, _) = ctx.alloc_host(nt * cols * 4, Some(unsafe { std::slice::from_raw_parts(xdata.as_ptr().cast(), nt * cols * 4) }));
            let (_, _, ya, yp) = ctx.alloc_host(nt * rows * 4, None);
            let mut pc = vec![];
            push_u64(&mut pc, wa); push_u64(&mut pc, xa); push_u64(&mut pc, ya);
            push_u32(&mut pc, rows as u32); push_u32(&mut pc, cols as u32);
            push_u32(&mut pc, cols as u32); push_u32(&mut pc, rows as u32);
            push_u32(&mut pc, nt as u32); push_f32(&mut pc, 1.0);
            for spec in &args[9..] {
                let mut it = spec.split(':');
                let spv = it.next().unwrap();
                let rpw: u32 = it.next().unwrap().parse().unwrap();
                let label = it.next().unwrap_or(spv);
                let pipe = ctx.load_pipe(spv, &[]);
                let dt = ctx.run_timed(pipe, &pc, (rows as u32).div_ceil(rpw), 1, iters, 3);
                let sum: f64 = if yp.is_null() { 0.0 } else {
                    let y = unsafe { std::slice::from_raw_parts(yp.cast::<f32>(), nt * rows) };
                    y.iter().map(|&v| v as f64).sum()
                };
                println!("{label:28} nt={nt:<2} {:6.1} us ({:5.1} GB/s w) sum={sum:.3}", dt * 1e6, wb as f64 / dt / 1e9);
                unsafe { ctx.dev.destroy_pipeline(pipe, None); }
            }
        }
        _ => panic!("unknown mode {mode}"),
    }
}
