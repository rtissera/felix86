// felix86 embedded as a system emulator's guest CPU (embed.h)
#include "felix86/embed/embed.h"
#include <cstdio>
#include "biscuit/cpuinfo.hpp"
#include "felix86/common/config.hpp"
#include "felix86/common/global.hpp"
#include "felix86/common/state.hpp"
#include "felix86/common/utility.hpp"
#include "felix86/hle/mmap.hpp"
#include "felix86/v2/handlers.hpp"
#include "felix86/v2/recompiler.hpp"

bool g_embed = false;

static F86eConfig s_config;
static uint64_t s_tsc_ratio_q32;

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

bool f86e_init(const F86eConfig* config) {
    s_config = *config;
    g_embed = true;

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
    return s_config.hook_query && s_config.hook_query(s_config.user, (uint32_t)rip);
}

uint64_t f86e_tsc_ratio_q32() {
    return s_tsc_ratio_q32;
}

void f86e_invalidate(uint32_t va, uint32_t len) {
    const u64 end = len ? (u64)va + len : 0x100000000ull;
    Recompiler::invalidateRangeGlobal(len ? va : 0, end, "host", InvalidationKind::Reset);
}

extern "C" void felix86_embed_sysop(ThreadState* state, uint64_t info) {
    const uint32_t kind = info & 0xFF, length = (info >> 8) & 0xFF;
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
    case ZYDIS_MNEMONIC_SGDT:
    case ZYDIS_MNEMONIC_SIDT:
    case ZYDIS_MNEMONIC_STR:
    case ZYDIS_MNEMONIC_SLDT:
        return F86E_SYSOP_OTHER;
    default:
        break;
    }
    return implemented ? F86E_SYSOP_NONE : F86E_SYSOP_UD2;
}
