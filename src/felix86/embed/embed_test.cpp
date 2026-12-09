// embed.h's test: x86-32 code in a low mapping, run through system ops
// (CPUID, an INT 3Fh with a 2-byte ordinal after it, an interrupt requested
// from another thread while the guest loops) to HLT; then a second run with
// RDTSC on the host's clock and a hook in the middle of a block; then x87
// single precision once the guest selects it; then state restored from an
// FXSAVE image; then a load the host faults on and emulates.
#include <atomic>
#include <cstdio>
#include <csignal>
#include <cstring>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include "felix86/embed/embed.h"

static const uint32_t BASE = 0x100000;

// 00: B8 01 00 00 00     mov eax, 1
// 05: 0F A2              cpuid                 -> CPUID: eax = 0x686
// 07: 89 C3              mov ebx, eax
// 09: CD 3F 34 12        int 3Fh, ordinal 1234 -> INT: ecx = ordinal, eip += 4
// 0D: 90 90              nop; nop               (esi 0 from the host: the
//                                               interrupt may come first)
// 0F: 31 D2              xor edx, edx
// 11: 42                 inc edx               (loop: until the interrupt sets esi)
// 12: 85 F6              test esi, esi
// 14: 74 FB              jz 0x11
// 16: 64 A1 10 00 00 00  mov eax, fs:[0x10]    (fs base = BASE + 0x100: 0xCAFEF00D)
// 1C: F4                 hlt
static const uint8_t k_code[] = {0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0xA2, 0x89, 0xC3, 0xCD, 0x3F, 0x34, 0x12, 0x90, 0x90,
                                 0x31, 0xD2, 0x42, 0x85, 0xF6, 0x74, 0xFB, 0x64, 0xA1, 0x10, 0x00, 0x00, 0x00, 0xF4};

// 40: B9 05 00 00 00     mov ecx, 5
// 45: 0F 31              rdtsc
// 47: 89 C6              mov esi, eax
// 49: 89 D7              mov edi, edx
// 4B: 41                 inc ecx               (hooked: ebx = 0x77, then it runs)
// 4C: F4                 hlt
static const uint8_t k_code2[] = {0xB9, 0x05, 0x00, 0x00, 0x00, 0x0F, 0x31, 0x89, 0xC6, 0x89, 0xD7, 0x41, 0xF4};
static const uint32_t HOOKED = BASE + 0x4B;
static const uint64_t TSC_HZ = 733333333, TIMEBASE_HZ = 10000000;

// 60: BB 11 11 00 00     mov ebx, 0x1111       (in a host register only)
// 65: A1 00 00 11 00     mov eax, [0x110000]   (no access: the host gives 0x5A5A)
// 6A: 43                 inc ebx
// 6B: F4                 hlt
static const uint8_t k_code3[] = {0xBB, 0x11, 0x11, 0x00, 0x00, 0xA1, 0x00, 0x00, 0x11, 0x00, 0x43, 0xF4};
static const uint32_t NOACCESS = BASE + 0x10000;

// 80: D9 05 00 02 10 00  fld dword [0x100200]   (1.0f)
// 86: D8 35 04 02 10 00  fdiv dword [0x100204]  (3.0f)
// 8C: DD 1D 10 02 10 00  fstp qword [0x100210]  (a double third)
// 92: D9 2D 08 02 10 00  fldcw [0x100208]       (0x007F: single precision)
// 98: 0F A2              cpuid                  (the host checks FCW after it)
// 9A: D9 05 00 02 10 00  fld dword [0x100200]
// A0: D8 35 04 02 10 00  fdiv dword [0x100204]
// A6: DD 1D 18 02 10 00  fstp qword [0x100218]  (a single third)
// AC: F4                 hlt
static const uint8_t k_code4[] = {0xD9, 0x05, 0x00, 0x02, 0x10, 0x00, 0xD8, 0x35, 0x04, 0x02, 0x10, 0x00, 0xDD, 0x1D, 0x10, 0x02, 0x10,
                                  0x00, 0xD9, 0x2D, 0x08, 0x02, 0x10, 0x00, 0x0F, 0xA2, 0xD9, 0x05, 0x00, 0x02, 0x10, 0x00, 0xD8, 0x35,
                                  0x04, 0x02, 0x10, 0x00, 0xDD, 0x1D, 0x18, 0x02, 0x10, 0x00, 0xF4};

// C0: 66 0F 7E C0        movd eax, xmm0
// C4: DD 1D 20 02 10 00  fstp qword [0x100220]
// CA: F4                 hlt
static const uint8_t k_code5[] = {0x66, 0x0F, 0x7E, 0xC0, 0xDD, 0x1D, 0x20, 0x02, 0x10, 0x00, 0xF4};

static int s_interrupts, s_cpuids, s_ints, s_hooks, s_faults, s_singles;
static F86eCpu* s_cpu;
static uint32_t s_fault_eip, s_fault_ebx, s_fault_eip_at;

static void segv(int, siginfo_t* info, void* uc) {
    if ((uintptr_t)info->si_addr != NOACCESS) {
        abort();
    }
    s_fault_eip_at = f86e_guest_eip_at(s_cpu, ((ucontext_t*)uc)->uc_mcontext.__gregs[0]);
    if (!f86e_fault_frame(s_cpu, uc)) {
        abort();
    }
    s_faults++;
    s_fault_eip = f86e_eip(s_cpu);
    s_fault_ebx = f86e_gpr(s_cpu, F86E_EBX);
    f86e_set_gpr(s_cpu, F86E_EAX, 0x5A5A);
    f86e_set_eip(s_cpu, s_fault_eip + 5);
    f86e_fault_resume(s_cpu, uc);
}

static bool hook_query(void*, uint32_t eip) {
    return eip == HOOKED;
}

static uint64_t to_tsc(uint64_t ticks) {
    return (uint64_t)(((unsigned __int128)ticks * (uint64_t)(((unsigned __int128)TSC_HZ << 32) / TIMEBASE_HZ)) >> 32);
}

static bool sysop_kind(F86eCpu* cpu, uint32_t kind, uint32_t length);

static bool sysop(void*, F86eCpu* cpu, uint32_t kind, uint32_t length) {
    const bool handled = sysop_kind(cpu, kind, length);
    if (f86e_x87_single_check(cpu)) {
        s_singles++;
    }
    return handled;
}

static bool sysop_kind(F86eCpu* cpu, uint32_t kind, uint32_t length) {
    const uint32_t eip = f86e_eip(cpu);
    switch (kind) {
    case F86E_SYSOP_CPUID:
        s_cpuids++;
        f86e_set_gpr(cpu, F86E_EAX, 0x686);
        f86e_set_eip(cpu, eip + length);
        return true;
    case F86E_SYSOP_INT: {
        const uint8_t* p = (const uint8_t*)(uintptr_t)eip;
        if (p[0] != 0xCD || p[1] != 0x3F) {
            return false;
        }
        s_ints++;
        f86e_set_gpr(cpu, F86E_ECX, p[2] | p[3] << 8);
        f86e_set_eip(cpu, eip + 4);
        return true;
    }
    case F86E_SYSOP_HOOK:
        if (eip != HOOKED || length != 0) {
            return false;
        }
        s_hooks++;
        f86e_set_gpr(cpu, F86E_EBX, 0x77);
        f86e_bypass_hook(cpu);
        return true;
    case F86E_SYSOP_INTERRUPT:
        s_interrupts++;
        f86e_clear_interrupt(cpu);
        f86e_set_gpr(cpu, F86E_ESI, 1); // EIP unchanged: the block runs next
        return true;
    default:
        fprintf(stderr, "unexpected system op %u at %08x\n", kind, eip);
        return false;
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    void* mem = mmap((void*)(uintptr_t)BASE, 0x10000, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (mem != (void*)(uintptr_t)BASE) {
        perror("mmap");
        return 1;
    }
    memcpy(mem, k_code, sizeof(k_code));
    memcpy((uint8_t*)mem + 0x40, k_code2, sizeof(k_code2));
    memcpy((uint8_t*)mem + 0x60, k_code3, sizeof(k_code3));
    memcpy((uint8_t*)mem + 0x80, k_code4, sizeof(k_code4));
    memcpy((uint8_t*)mem + 0xC0, k_code5, sizeof(k_code5));
    const float one = 1.0f, three = 3.0f;
    const uint16_t cw_single = 0x007F;
    memcpy((uint8_t*)mem + 0x200, &one, 4);
    memcpy((uint8_t*)mem + 0x204, &three, 4);
    memcpy((uint8_t*)mem + 0x208, &cw_single, 2);
    if (mmap((void*)(uintptr_t)NOACCESS, 0x1000, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) != (void*)(uintptr_t)NOACCESS) {
        perror("mmap");
        return 1;
    }
    const uint32_t magic = 0xCAFEF00D;
    memcpy((uint8_t*)mem + 0x110, &magic, 4);

    F86eConfig config{};
    config.sysop = sysop;
    config.x87_reduced = 1;
    config.hook_query = hook_query;
    config.tsc_hz = TSC_HZ;
    config.timebase_hz = TIMEBASE_HZ; // qemu-user has no hwprobe for it
    if (!f86e_init(&config)) {
        fprintf(stderr, "host lacks rv64gv_zba_zbb_zbs\n");
        return 1;
    }
    F86eCpu* cpu = f86e_cpu_create();
    s_cpu = cpu;
    f86e_set_eip(cpu, BASE);
    f86e_set_gpr(cpu, F86E_ESP, BASE + 0x8000);
    f86e_set_gpr(cpu, F86E_ESI, 0);
    f86e_set_fs_base(cpu, BASE + 0x100);

    std::thread irq([cpu] {
        usleep(20000);
        f86e_request_interrupt(cpu);
    });
    f86e_run(cpu);
    irq.join();

    const uint32_t eax = f86e_gpr(cpu, F86E_EAX), ebx = f86e_gpr(cpu, F86E_EBX), ecx = f86e_gpr(cpu, F86E_ECX), edx = f86e_gpr(cpu, F86E_EDX);
    const bool ok = ebx == 0x686 && ecx == 0x1234 && f86e_gpr(cpu, F86E_ESI) == 1 && edx > 0 && eax == magic && f86e_eip(cpu) == BASE + 0x1C &&
                    s_cpuids == 1 && s_ints == 1 && s_interrupts == 1;
    printf("%s: eax %08x ebx %08x ecx %08x edx %u (loops) eip %08x; cpuid %d, int %d, interrupts %d\n", ok ? "PASS" : "FAIL", eax, ebx, ecx, edx,
           f86e_eip(cpu), s_cpuids, s_ints, s_interrupts);

    // second run: RDTSC from a guest count of 20000 ticks, less 10000 the
    // emulation was paused for
    f86e_guest_cycles_set(cpu, 20000);
    f86e_cycle_offset_add(cpu, 10000);
    const uint64_t before = to_tsc(f86e_guest_cycles(cpu));
    f86e_set_eip(cpu, BASE + 0x40);
    f86e_run(cpu);
    const uint64_t after = to_tsc(f86e_guest_cycles(cpu));
    const uint64_t tsc = (uint64_t)f86e_gpr(cpu, F86E_EDI) << 32 | f86e_gpr(cpu, F86E_ESI);
    const bool ok2 = tsc >= before && tsc <= after && f86e_gpr(cpu, F86E_ECX) == 6 && f86e_gpr(cpu, F86E_EBX) == 0x77 && s_hooks == 1 &&
                     f86e_eip(cpu) == BASE + 0x4C;
    printf("%s: rdtsc %llu in [%llu, %llu], ecx %u ebx %08x eip %08x; hooks %d\n", ok2 ? "PASS" : "FAIL", (unsigned long long)tsc,
           (unsigned long long)before, (unsigned long long)after, f86e_gpr(cpu, F86E_ECX), f86e_gpr(cpu, F86E_EBX), f86e_eip(cpu), s_hooks);

    // third run: x87 precision control
    f86e_set_eip(cpu, BASE + 0x80);
    f86e_run(cpu);
    double r1, r2;
    memcpy(&r1, (uint8_t*)mem + 0x210, 8);
    memcpy(&r2, (uint8_t*)mem + 0x218, 8);
    const bool ok3 = r1 == 1.0 / 3.0 && r2 == (double)(1.0f / 3.0f) && s_singles == 1 && f86e_x87_single() && f86e_eip(cpu) == BASE + 0xAC;
    printf("%s: 1/3 %.17g then %.17g (single %.17g); singles %d\n", ok3 ? "PASS" : "FAIL", r1, r2, (double)(1.0f / 3.0f), s_singles);

    // fourth run: an FXSAVE image with XMM0 and ST(0) = 2.5 (TOP 7)
    alignas(16) uint8_t fx[512], fx2[512];
    f86e_fxsave(cpu, fx);
    uint16_t fcw;
    uint32_t mxcsr;
    memcpy(&fcw, fx, 2);
    memcpy(&mxcsr, fx + 24, 4);
    const uint64_t f80_sig = 0xA000000000000000ull;
    const uint16_t f80_exp = 0x4000, fsw = 7 << 11;
    const uint32_t x0 = 0x12345678;
    memcpy(fx + 2, &fsw, 2);
    fx[4] = 0x80; // abridged tags: physical register 7 valid
    memcpy(fx + 32, &f80_sig, 8);
    memcpy(fx + 40, &f80_exp, 2);
    memcpy(fx + 160, &x0, 4);
    fx[F86E_FX_MMX_MARK] = 0;
    f86e_fxrstor(cpu, fx);
    f86e_fxsave(cpu, fx2);
    const bool same = !memcmp(fx2 + 32, fx + 32, 10) && !memcmp(fx2 + 160, fx + 160, 16) && !memcmp(fx2, fx, 6);
    f86e_set_eip(cpu, BASE + 0xC0);
    f86e_run(cpu);
    double r3;
    memcpy(&r3, (uint8_t*)mem + 0x220, 8);
    const bool ok5 = fcw == 0x007F && mxcsr == 0x1F80 && same && r3 == 2.5 && f86e_gpr(cpu, F86E_EAX) == x0 && f86e_eip(cpu) == BASE + 0xCA;
    printf("%s: fcw %04x mxcsr %08x, image round trip %s, then xmm0 %08x st0 %g\n", ok5 ? "PASS" : "FAIL", fcw, mxcsr, same ? "same" : "differs",
           f86e_gpr(cpu, F86E_EAX), r3);

    // last run (qemu-user has no vector state in signal frames: needs a
    // kernel): the fault
    struct sigaction sa {};
    sa.sa_sigaction = segv;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, nullptr);
    f86e_set_eip(cpu, BASE + 0x60);
    f86e_run(cpu);
    const bool ok4 = s_faults == 1 && s_fault_eip == BASE + 0x65 && s_fault_eip_at == BASE + 0x65 && s_fault_ebx == 0x1111 &&
                     f86e_gpr(cpu, F86E_EAX) == 0x5A5A && f86e_gpr(cpu, F86E_EBX) == 0x1112 && f86e_eip(cpu) == BASE + 0x6B;
    printf("%s: fault at %08x (host pc: %08x) ebx %08x; then eax %08x ebx %08x eip %08x; faults %d\n", ok4 ? "PASS" : "FAIL", s_fault_eip,
           s_fault_eip_at, s_fault_ebx, f86e_gpr(cpu, F86E_EAX), f86e_gpr(cpu, F86E_EBX), f86e_eip(cpu), s_faults);

    return ok && ok2 && ok4 && ok3 ? 0 : 1;
}
