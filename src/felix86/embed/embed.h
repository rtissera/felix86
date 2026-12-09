// felix86 embedded as the guest CPU of a system emulator (REG-XB, an Xbox
// emulator): no Linux process emulation. The host owns guest memory (guest
// address = host address, the guest's 4 GiB mapped low by the host), takes
// privileged and system instructions as "system ops", and drives one guest
// CPU thread.
//
// System ops: the translated code writes the guest state back, sets EIP to
// the instruction and calls the host with its kind and length; the host
// changes the state (EIP to resume at included: nothing advances it) and the
// dispatcher goes on at EIP. HLT returns from f86e_run.
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The kinds, in the order of REG-XB's NcSysOp (and FEX's SystemOpKind)
enum F86eSysOp {
    F86E_SYSOP_NONE = 0,
    F86E_SYSOP_IN,
    F86E_SYSOP_OUT,
    F86E_SYSOP_INS,
    F86E_SYSOP_OUTS,
    F86E_SYSOP_CLI,
    F86E_SYSOP_STI,
    F86E_SYSOP_HLT,
    F86E_SYSOP_INT,
    F86E_SYSOP_INTO,
    F86E_SYSOP_INT1,
    F86E_SYSOP_INT3,
    F86E_SYSOP_UD2,
    F86E_SYSOP_RDMSR,
    F86E_SYSOP_WRMSR,
    F86E_SYSOP_RDPMC,
    F86E_SYSOP_WBINVD,
    F86E_SYSOP_INVD,
    F86E_SYSOP_INVLPG,
    F86E_SYSOP_CLTS,
    F86E_SYSOP_MOVCR,
    F86E_SYSOP_MOVDR,
    F86E_SYSOP_LGDT,
    F86E_SYSOP_LIDT,
    F86E_SYSOP_LLDT,
    F86E_SYSOP_LTR,
    F86E_SYSOP_LMSW,
    F86E_SYSOP_CPUID,
    F86E_SYSOP_OTHER,
    // not an instruction: an interrupt was requested, EIP is the first
    // instruction of the block about to run, length 0
    F86E_SYSOP_INTERRUPT,
    // not an instruction: EIP is a hooked instruction about to run, length 0
    F86E_SYSOP_HOOK,
};

enum { F86E_EAX, F86E_ECX, F86E_EDX, F86E_EBX, F86E_ESP, F86E_EBP, F86E_ESI, F86E_EDI };

typedef struct F86eCpu F86eCpu; // a guest CPU thread (felix86's ThreadState)

// false: the host couldn't handle it (the emulation stops)
typedef bool (*F86eSysopFn)(void* user, F86eCpu* cpu, uint32_t kind, uint32_t length);

typedef struct F86eConfig {
    F86eSysopFn sysop;
    void* user;
    // x87: 0 = 80-bit (softfloat), 1 = 64-bit floats
    int x87_reduced;
    // Hooked guest addresses, asked at translation time (optional): the CPU
    // exits there as F86E_SYSOP_HOOK. Answers must stay put for translated
    // code (f86e_invalidate when they change).
    bool (*hook_query)(void* user, uint32_t eip);
    // RDTSC's frequency in Hz (0: felix86's own scaling of rdtime). With one,
    // RDTSC counts from rdtime less the ticks f86e_cycle_offset_add left out.
    uint64_t tsc_hz;
    // rdtime's frequency in Hz (0: the kernel's, from hwprobe or the device
    // tree)
    uint64_t timebase_hz;
    // What SIDT and SGDT store
    uint32_t idt_base, gdt_base;
    uint16_t idt_limit, gdt_limit;
} F86eConfig;

// Once per process, before any CPU. False: the host lacks rv64gv_zba_zbb_zbs,
// or tsc_hz was given and rdtime's frequency is unknown.
bool f86e_init(const F86eConfig* config);

// A CPU for the calling thread (felix86 keeps its state pointer in gp: the
// thread that runs it must not use gp otherwise)
F86eCpu* f86e_cpu_create(void);

// Runs from the CPU's EIP until the guest executes HLT (EIP then at the HLT)
void f86e_run(F86eCpu* cpu);

uint32_t f86e_gpr(const F86eCpu* cpu, int reg);
void f86e_set_gpr(F86eCpu* cpu, int reg, uint32_t value);
uint32_t f86e_eip(const F86eCpu* cpu);
void f86e_set_eip(F86eCpu* cpu, uint32_t eip);
uint32_t f86e_eflags(const F86eCpu* cpu);
void f86e_set_eflags(F86eCpu* cpu, uint32_t eflags);
void f86e_set_fs_base(F86eCpu* cpu, uint32_t base);

// The host program's gp. Callbacks get it; a host signal handler that may
// run on the CPU's thread (where translated code holds its state in gp) and
// calls into code linked with relaxation loads it first (sigreturn puts
// the interrupted value back).
uint64_t f86e_host_gp(void);

// From any thread: the CPU exits as F86E_SYSOP_INTERRUPT at its next block
// entry and keeps doing so until f86e_clear_interrupt
void f86e_request_interrupt(F86eCpu* cpu);
void f86e_clear_interrupt(F86eCpu* cpu);

// The guest's 8 GPRs (x86 order, 64-bit slots, low 32 bits used) and EIP
// in place, for code that moves all of them at once
uint64_t* f86e_gprs(F86eCpu* cpu);
uint64_t* f86e_rip(F86eCpu* cpu);

// The FPU and SSE state as felix86 holds it. x87 / MMX registers by
// physical number (ST(i) is regs[(TOP + i) & 7]): with the reduced x87 a
// double's bits in [0], else the 80-bit value; MMX values in [0]. TOP in
// sw bits 11-13, tw abridged (a bit per physical register).
typedef struct F86eFpu {
    uint64_t regs[8][2];
    uint64_t xmm[8][2];
    uint32_t mxcsr;
    uint16_t cw, sw;
    uint8_t tw;
} F86eFpu;
void f86e_fpu(const F86eCpu* cpu, F86eFpu* fpu);
// (registers taken as x87 values: felix86 keeps them as they are either way)
void f86e_set_fpu(F86eCpu* cpu, const F86eFpu* fpu);

// The x87, MMX and SSE state as FXSAVE's 512-byte image (32-bit format:
// XMM0-7), for savestates. With the reduced x87, a nonzero byte 464 (an area
// FXSAVE leaves to software) marks registers that hold MMX values, not
// x87 ones: f86e_fxrstor takes them back as they are.
void f86e_fxsave(const F86eCpu* cpu, void* area);
void f86e_fxrstor(F86eCpu* cpu, const void* area);
enum { F86E_FX_MMX_MARK = 464 };

// Segment registers: selectors, and the bases the translated code uses
enum { F86E_ES, F86E_CS, F86E_SS, F86E_DS, F86E_FS, F86E_GS };
uint16_t f86e_seg(const F86eCpu* cpu, int seg);
void f86e_set_seg(F86eCpu* cpu, int seg, uint16_t selector, uint32_t base);
uint32_t f86e_seg_base(const F86eCpu* cpu, int seg);

// Inside an F86E_SYSOP_HOOK: the hooked instruction at EIP runs next time
void f86e_bypass_hook(F86eCpu* cpu);

// The host's rdtime counter
uint64_t f86e_host_cycles(void);
// RDTSC leaves out ticks more rdtime ticks (the time the emulation was paused)
void f86e_cycle_offset_add(F86eCpu* cpu, uint64_t ticks);
// The guest's count in rdtime ticks, and setting it (it goes on from there)
uint64_t f86e_guest_cycles(const F86eCpu* cpu);
void f86e_guest_cycles_set(F86eCpu* cpu, uint64_t ticks);

// A host fault (ucontext a ucontext_t*) in translated code, taken as a guest
// exception: true with the guest state at the faulting instruction (EIP is
// that instruction), false when the host PC isn't in translated code. The
// state may then be changed (an exception frame pushed, EIP at a handler);
// f86e_fault_resume makes the guest run from it when the signal handler
// returns.
bool f86e_fault_frame(F86eCpu* cpu, void* ucontext);
void f86e_fault_resume(F86eCpu* cpu, void* ucontext);
// The guest EIP a host PC in translated code runs, or 0
uint32_t f86e_guest_eip_at(F86eCpu* cpu, uintptr_t host_pc);

// Reduced x87 (x87_reduced): call it after a system op that may have changed
// FCW. The first time it selects single precision, results from then on
// round to single while it does (translations are dropped to carry it);
// true that once. Guests that never select it keep plain doubles.
bool f86e_x87_single_check(F86eCpu* cpu);
// Whether that happened, and turning it on again in a new run (a savestate's)
bool f86e_x87_single(void);
void f86e_x87_single_restore(void);

// Drops the translations of [va, va + len) (len 0: everything)
void f86e_invalidate(uint32_t va, uint32_t len);

#ifdef __cplusplus
}

#include <Zydis/Zydis.h>

// compile time: the system op an instruction is, 0 if none
uint32_t f86e_sysop_kind(const ZydisDecodedInstruction& instruction, const ZydisDecodedOperand* operands, bool implemented);

bool f86e_hooked(uint64_t rip);
// RDTSC = (rdtime - offset) * this >> 32, 0 without F86eConfig::tsc_hz
uint64_t f86e_tsc_ratio_q32();
bool f86e_x87_single_on();
void f86e_descriptor_table(bool gdt, uint64_t* base, uint64_t* limit);

extern bool g_embed;

struct ThreadState;
extern "C" void felix86_embed_sysop(ThreadState* state, uint64_t info);
#endif
