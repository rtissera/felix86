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
} F86eConfig;

// Once per process, before any CPU. False: the host lacks rv64gv_zba_zbb_zbs.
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

// From any thread: the CPU exits as F86E_SYSOP_INTERRUPT at its next block
// entry and keeps doing so until f86e_clear_interrupt
void f86e_request_interrupt(F86eCpu* cpu);
void f86e_clear_interrupt(F86eCpu* cpu);

// Drops the translations of [va, va + len) (len 0: everything)
void f86e_invalidate(uint32_t va, uint32_t len);

#ifdef __cplusplus
}

#include <Zydis/Zydis.h>

// compile time: the system op an instruction is, 0 if none
uint32_t f86e_sysop_kind(const ZydisDecodedInstruction& instruction, const ZydisDecodedOperand* operands, bool implemented);

extern bool g_embed;

struct ThreadState;
extern "C" void felix86_embed_sysop(ThreadState* state, uint64_t info);
#endif
