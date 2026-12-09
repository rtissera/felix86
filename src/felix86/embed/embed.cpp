// felix86 embedded as a system emulator's guest CPU (embed.h)
#include "felix86/embed/embed.h"
#include <atomic>
#include <cstdio>
#include <cstring>
#include "biscuit/cpuinfo.hpp"
#include "felix86/common/config.hpp"
#include "felix86/common/global.hpp"
#include "felix86/common/state.hpp"
#include "felix86/common/utility.hpp"
#include "felix86/common/xsave.hpp"
#include "felix86/hle/mmap.hpp"
#include "felix86/hle/signals.hpp"
#include "felix86/v2/handlers.hpp"
#include "felix86/v2/recompiler.hpp"

bool g_embed = false;

static F86eConfig s_config;
static uint64_t s_tsc_ratio_q32;
static std::atomic<bool> s_x87_single;

// rdtime's frequency: hwprobe (Linux 6.11), else the device tree's
static u64 timebase_frequency() {
    u64 freq = rdtime_frequency();
    if (freq == 0) {
        FILE* f = fopen("/proc/device-tree/cpus/timebase-frequency", "rb");
        if (f) {
            u8 be[4];
            if (fread(be, 1, 4, f) == 4) {
                freq = (u32)be[0] << 24 | (u32)be[1] << 16 | (u32)be[2] << 8 | be[3];
            }
            fclose(f);
        }
    }
    return freq;
}

// The host program's gp (its __global_pointer$, the same on every thread).
// Translated code keeps the ThreadState in gp: the host's callbacks run
// with its own, as code linked with relaxation (the front end's) uses it.
static u64 s_host_gp;

namespace {
struct HostGp {
    u64 saved;
    HostGp() {
        asm volatile("mv %0, gp" : "=r"(saved));
        asm volatile("mv gp, %0" : : "r"(s_host_gp));
    }
    ~HostGp() {
        asm volatile("mv gp, %0" : : "r"(saved));
    }
};
} // namespace

uint64_t f86e_host_gp() {
    return s_host_gp;
}

bool f86e_init(const F86eConfig* config) {
    s_config = *config;
    g_embed = true;
    asm volatile("mv %0, gp" : "=r"(s_host_gp));

    // The core writes guest code from C (DMA, its HLE, patches): no write
    // protection of translated pages, the host invalidates instead
    g_config.protect_pages = false;
    g_config.guest_memory_tracking_enabled = false;
    g_config.reduced_precision = config->x87_reduced ? 1 : 0;
    g_config.no_avx = true; // a Pentium III: SSE only
    g_config.no_avx2 = true;

    initialize_extensions();
    biscuit::CPUInfo cpuinfo;
    Extensions::VLEN = cpuinfo.GetVlenb() * 8;
    if (!(Extensions::G && Extensions::V && Extensions::Zba && Extensions::Zbb && Extensions::Zbs)) {
        return false;
    }

    if (config->tsc_hz) {
        const u64 freq = config->timebase_hz ? config->timebase_hz : timebase_frequency();
        if (freq == 0) {
            return false;
        }
        s_tsc_ratio_q32 = (u64)(((unsigned __int128)config->tsc_hz << 32) / freq);
    }

    Handlers::initialize();
    g_mapper = std::make_unique<Mapper>();
    return true;
}

static ThreadState* S(F86eCpu* cpu) {
    return reinterpret_cast<ThreadState*>(cpu);
}

static const ThreadState* S(const F86eCpu* cpu) {
    return reinterpret_cast<const ThreadState*>(cpu);
}

F86eCpu* f86e_cpu_create(void) {
    ThreadState* state = ThreadState::Create(nullptr);
    state->ctx.cs = 0x23; // felix86's 32-bit user CS: its 32-bit mode
    return reinterpret_cast<F86eCpu*>(state);
}

void f86e_run(F86eCpu* cpu) {
    ThreadState* state = S(cpu);
    ThreadState::Set(state);
    state->recompiler->enterDispatcher(state);
}

uint32_t f86e_gpr(const F86eCpu* cpu, int reg) {
    return (uint32_t)S(cpu)->ctx.gprs[reg];
}

void f86e_set_gpr(F86eCpu* cpu, int reg, uint32_t value) {
    S(cpu)->ctx.gprs[reg] = value;
}

uint32_t f86e_eip(const F86eCpu* cpu) {
    return (uint32_t)S(cpu)->ctx.rip;
}

void f86e_set_eip(F86eCpu* cpu, uint32_t eip) {
    S(cpu)->ctx.rip = eip;
}

uint32_t f86e_eflags(const F86eCpu* cpu) {
    return (uint32_t)S(cpu)->ctx.GetFlags();
}

void f86e_set_eflags(F86eCpu* cpu, uint32_t eflags) {
    S(cpu)->ctx.SetFlags(eflags);
}

void f86e_set_fs_base(F86eCpu* cpu, uint32_t base) {
    S(cpu)->ctx.fsbase = base;
}

void f86e_request_interrupt(F86eCpu* cpu) {
    __atomic_store_n(&S(cpu)->embed_irq, 1, __ATOMIC_RELEASE);
}

void f86e_clear_interrupt(F86eCpu* cpu) {
    __atomic_store_n(&S(cpu)->embed_irq, 0, __ATOMIC_RELEASE);
}

uint64_t* f86e_gprs(F86eCpu* cpu) {
    return S(cpu)->ctx.gprs;
}

uint64_t* f86e_rip(F86eCpu* cpu) {
    return &S(cpu)->ctx.rip;
}

void f86e_fpu(const F86eCpu* cpu, F86eFpu* fpu) {
    const UserContext& ctx = S(cpu)->ctx;
    memset(fpu, 0, sizeof(*fpu));
    for (int i = 0; i < 8; i++) {
        memcpy(fpu->regs[i], &ctx.st[i], sizeof(Float80));
        memcpy(fpu->xmm[i], &ctx.xmm[i], 16);
    }
    fpu->mxcsr = ctx.mxcsr;
    fpu->cw = ctx.fpu_cw;
    fpu->sw = (u16)((ctx.fpu_top << 11) | (ctx.fpu_sw & ~(7 << 11)));
    fpu->tw = ctx.fpu_tw;
}

void f86e_set_fpu(F86eCpu* cpu, const F86eFpu* fpu) {
    UserContext& ctx = S(cpu)->ctx;
    for (int i = 0; i < 8; i++) {
        memcpy(&ctx.st[i], fpu->regs[i], sizeof(Float80));
        memcpy(&ctx.xmm[i], fpu->xmm[i], 16);
    }
    ctx.mxcsr = fpu->mxcsr;
    ctx.rmode_sse = rounding_mode(x86RoundingMode((ctx.mxcsr >> 13) & 3));
    ctx.fpu_cw = fpu->cw;
    ctx.rmode_x87 = rounding_mode(x86RoundingMode((ctx.fpu_cw >> 10) & 3));
    ctx.fpu_sw = fpu->sw;
    ctx.fpu_top = (fpu->sw >> 11) & 7;
    ctx.fpu_tw = fpu->tw;
    ctx.x87_state = x87State::x87;
}

void f86e_fxsave(const F86eCpu* cpu, void* area) {
    const UserContext& ctx = S(cpu)->ctx;
    memset(area, 0, sizeof(fxsave_frame));
    fxsave_frame* data = (fxsave_frame*)area;
    const bool mmx = ctx.x87_state != x87State::x87;
    for (int i = 0; i < 8; i++) {
        const Float80& st = ctx.st[(ctx.fpu_top + i) & 7]; // the image's ST(i)
        if (!g_config.reduced_precision) {
            memcpy(data->st[i].st, &st, sizeof(Float80));
        } else if (mmx) {
            const u16 ones = 0xFFFF; // as an MMX write leaves the exponent
            memcpy(&data->st[i].st[0], &st.significand, 8);
            memcpy(&data->st[i].st[8], &ones, 2);
        } else {
            double f64;
            memcpy(&f64, &st.significand, 8);
            const Float80 f80 = f64_to_80(f64);
            memcpy(data->st[i].st, &f80, sizeof(Float80));
        }
    }
    data->fcw = ctx.fpu_cw;
    data->fsw = (u16)((ctx.fpu_top << 11) | (ctx.fpu_sw & ~(7 << 11)));
    data->ftw = ctx.fpu_tw;
    data->fip = (u32)ctx.fpu_ip;
    data->mxcsr = ctx.mxcsr;
    data->mxcsr_mask = 0xFFFF;
    for (int i = 0; i < 8; i++) {
        data->xmms[i] = ctx.xmm[i];
    }
    if (g_config.reduced_precision && mmx) {
        ((u8*)area)[F86E_FX_MMX_MARK] = 1;
    }
}

void f86e_fxrstor(F86eCpu* cpu, const void* area) {
    UserContext& ctx = S(cpu)->ctx;
    const fxsave_frame* data = (const fxsave_frame*)area;
    const bool mmx = g_config.reduced_precision && ((const u8*)area)[F86E_FX_MMX_MARK];
    ctx.fpu_cw = data->fcw;
    ctx.fpu_sw = data->fsw;
    ctx.fpu_top = (data->fsw >> 11) & 7;
    ctx.fpu_tw = data->ftw;
    ctx.fpu_ip = (u32)data->fip;
    for (int i = 0; i < 8; i++) {
        Float80& st = ctx.st[(ctx.fpu_top + i) & 7];
        if (!g_config.reduced_precision) {
            memcpy(&st, data->st[i].st, sizeof(Float80));
        } else if (mmx) {
            memcpy(&st.significand, &data->st[i].st[0], 8);
        } else {
            Float80 f80;
            memcpy(&f80, data->st[i].st, sizeof(Float80));
            const double f64 = f80_to_64(&f80);
            memcpy(&st.significand, &f64, 8);
        }
    }
    ctx.x87_state = mmx ? x87State::MMX : x87State::x87;
    ctx.rmode_x87 = rounding_mode(x86RoundingMode((ctx.fpu_cw >> 10) & 3));
    ctx.mxcsr = data->mxcsr;
    ctx.rmode_sse = rounding_mode(x86RoundingMode((ctx.mxcsr >> 13) & 3));
    for (int i = 0; i < 8; i++) {
        ctx.xmm[i].data[0] = data->xmms[i].val[0];
        ctx.xmm[i].data[1] = data->xmms[i].val[1];
    }
}

static u64* seg_selector(UserContext& ctx, int seg, u64** base) {
    switch (seg) {
    case F86E_ES:
        *base = &ctx.esbase;
        return &ctx.es;
    case F86E_CS:
        *base = &ctx.csbase;
        return &ctx.cs;
    case F86E_SS:
        *base = &ctx.ssbase;
        return &ctx.ss;
    case F86E_DS:
        *base = &ctx.dsbase;
        return &ctx.ds;
    case F86E_FS:
        *base = &ctx.fsbase;
        return &ctx.fs;
    default:
        *base = &ctx.gsbase;
        return &ctx.gs;
    }
}

uint16_t f86e_seg(const F86eCpu* cpu, int seg) {
    u64* base;
    return (uint16_t)*seg_selector(const_cast<UserContext&>(S(cpu)->ctx), seg, &base);
}

uint32_t f86e_seg_base(const F86eCpu* cpu, int seg) {
    u64* base;
    seg_selector(const_cast<UserContext&>(S(cpu)->ctx), seg, &base);
    return (uint32_t)*base;
}

void f86e_set_seg(F86eCpu* cpu, int seg, uint16_t selector, uint32_t base) {
    u64* b;
    u64* sel = seg_selector(S(cpu)->ctx, seg, &b);
    if (seg != F86E_CS) { // felix86's CS stays its 32-bit user one: its mode
        *sel = selector;
    }
    *b = base;
}

void f86e_bypass_hook(F86eCpu* cpu) {
    S(cpu)->embed_hook_bypass = (uint32_t)S(cpu)->ctx.rip;
}

uint64_t f86e_host_cycles(void) {
    uint64_t t;
    asm volatile("rdtime %0" : "=r"(t));
    return t;
}

void f86e_cycle_offset_add(F86eCpu* cpu, uint64_t ticks) {
    S(cpu)->embed_tsc_offset += ticks;
}

uint64_t f86e_guest_cycles(const F86eCpu* cpu) {
    return f86e_host_cycles() - S(cpu)->embed_tsc_offset;
}

void f86e_guest_cycles_set(F86eCpu* cpu, uint64_t ticks) {
    S(cpu)->embed_tsc_offset = f86e_host_cycles() - ticks;
}

bool f86e_hooked(uint64_t rip) {
    if (!s_config.hook_query) {
        return false;
    }
    HostGp host_gp;
    return s_config.hook_query(s_config.user, (uint32_t)rip);
}

uint64_t f86e_tsc_ratio_q32() {
    return s_tsc_ratio_q32;
}

bool f86e_fault_frame(F86eCpu* cpu, void* ucontext) {
    return Signals::embedFaultFrame(S(cpu), (ucontext_t*)ucontext);
}

void f86e_fault_resume(F86eCpu* cpu, void* ucontext) {
    Signals::embedFaultResume(S(cpu), (ucontext_t*)ucontext);
}

uint32_t f86e_guest_eip_at(F86eCpu* cpu, uintptr_t host_pc) {
    return (uint32_t)Signals::embedGuestRip(S(cpu), host_pc);
}

bool f86e_x87_single_check(F86eCpu* cpu) {
    if (!s_config.x87_reduced || s_x87_single.load(std::memory_order_relaxed) || (S(cpu)->ctx.fpu_cw & 0x300)) {
        return false;
    }
    f86e_x87_single_restore();
    return true;
}

bool f86e_x87_single(void) {
    return s_x87_single.load(std::memory_order_relaxed);
}

void f86e_x87_single_restore(void) {
    if (s_config.x87_reduced && !s_x87_single.exchange(true)) {
        f86e_invalidate(0, 0);
    }
}

void f86e_descriptor_table(bool gdt, uint64_t* base, uint64_t* limit) {
    *base = gdt ? s_config.gdt_base : s_config.idt_base;
    *limit = gdt ? s_config.gdt_limit : s_config.idt_limit;
}

bool f86e_x87_single_on() {
    return s_x87_single.load(std::memory_order_relaxed);
}

void f86e_invalidate(uint32_t va, uint32_t len) {
    const u64 end = len ? (u64)va + len : 0x100000000ull;
    Recompiler::invalidateRangeGlobal(len ? va : 0, end, "host", InvalidationKind::Reset);
}

extern "C" void felix86_embed_sysop(ThreadState* state, uint64_t info) {
    const uint32_t kind = info & 0xFF, length = (info >> 8) & 0xFF;
    HostGp host_gp;
    if (!s_config.sysop(s_config.user, reinterpret_cast<F86eCpu*>(state), kind, length)) {
        ERROR("felix86 embed: system op %u at %08x not handled", kind, (uint32_t)state->ctx.rip);
    }
}

uint32_t f86e_sysop_kind(const ZydisDecodedInstruction& instruction, const ZydisDecodedOperand* operands, bool implemented) {
    switch (instruction.mnemonic) {
    case ZYDIS_MNEMONIC_IN:
        return F86E_SYSOP_IN;
    case ZYDIS_MNEMONIC_OUT:
        return F86E_SYSOP_OUT;
    case ZYDIS_MNEMONIC_INSB:
    case ZYDIS_MNEMONIC_INSW:
    case ZYDIS_MNEMONIC_INSD:
        return F86E_SYSOP_INS;
    case ZYDIS_MNEMONIC_OUTSB:
    case ZYDIS_MNEMONIC_OUTSW:
    case ZYDIS_MNEMONIC_OUTSD:
        return F86E_SYSOP_OUTS;
    case ZYDIS_MNEMONIC_CLI:
        return F86E_SYSOP_CLI;
    case ZYDIS_MNEMONIC_STI:
        return F86E_SYSOP_STI;
    case ZYDIS_MNEMONIC_HLT:
        return F86E_SYSOP_HLT;
    case ZYDIS_MNEMONIC_INT:
        return instruction.raw.imm[0].value.u == 3 ? F86E_SYSOP_INT3 : F86E_SYSOP_INT;
    case ZYDIS_MNEMONIC_INTO:
        return F86E_SYSOP_INTO;
    case ZYDIS_MNEMONIC_INT1:
        return F86E_SYSOP_INT1;
    case ZYDIS_MNEMONIC_INT3:
        return F86E_SYSOP_INT3;
    case ZYDIS_MNEMONIC_UD0:
    case ZYDIS_MNEMONIC_UD1:
    case ZYDIS_MNEMONIC_UD2:
        return F86E_SYSOP_UD2;
    case ZYDIS_MNEMONIC_RDMSR:
        return F86E_SYSOP_RDMSR;
    case ZYDIS_MNEMONIC_WRMSR:
        return F86E_SYSOP_WRMSR;
    case ZYDIS_MNEMONIC_RDPMC:
        return F86E_SYSOP_RDPMC;
    case ZYDIS_MNEMONIC_WBINVD:
        return F86E_SYSOP_WBINVD;
    case ZYDIS_MNEMONIC_INVD:
        return F86E_SYSOP_INVD;
    case ZYDIS_MNEMONIC_INVLPG:
        return F86E_SYSOP_INVLPG;
    case ZYDIS_MNEMONIC_CLTS:
        return F86E_SYSOP_CLTS;
    case ZYDIS_MNEMONIC_LGDT:
        return F86E_SYSOP_LGDT;
    case ZYDIS_MNEMONIC_LIDT:
        return F86E_SYSOP_LIDT;
    case ZYDIS_MNEMONIC_LLDT:
        return F86E_SYSOP_LLDT;
    case ZYDIS_MNEMONIC_LTR:
        return F86E_SYSOP_LTR;
    case ZYDIS_MNEMONIC_LMSW:
        return F86E_SYSOP_LMSW;
    case ZYDIS_MNEMONIC_CPUID:
        return F86E_SYSOP_CPUID;
    case ZYDIS_MNEMONIC_MOV:
        if (instruction.opcode_map == ZYDIS_OPCODE_MAP_0F && instruction.opcode >= 0x20 && instruction.opcode <= 0x23) {
            return (instruction.opcode & 1) ? F86E_SYSOP_MOVDR : F86E_SYSOP_MOVCR;
        }
        break;
    // the kernel's own: returns from its trap frames, and what a user-mode
    // translator can't do in ring 0
    case ZYDIS_MNEMONIC_IRET:
    case ZYDIS_MNEMONIC_IRETD:
    case ZYDIS_MNEMONIC_SYSENTER:
    case ZYDIS_MNEMONIC_SYSEXIT:
    case ZYDIS_MNEMONIC_SYSCALL:
    case ZYDIS_MNEMONIC_SYSRET:
    case ZYDIS_MNEMONIC_SWAPGS:
    case ZYDIS_MNEMONIC_XSETBV:
    case ZYDIS_MNEMONIC_STR:
    case ZYDIS_MNEMONIC_SLDT:
        return F86E_SYSOP_OTHER;
    default:
        break;
    }
    return implemented ? F86E_SYSOP_NONE : F86E_SYSOP_UD2;
}
