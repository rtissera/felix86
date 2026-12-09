// embed.h's first test: an x86-32 blob in a low mapping, run through system
// ops (CPUID, an INT 3Fh with a 2-byte ordinal after it, an interrupt
// requested from another thread while the guest loops) to HLT.
#include <atomic>
#include <cstdio>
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
// 0D: 31 F6              xor esi, esi
// 0F: 31 D2              xor edx, edx
// 11: 42                 inc edx               (loop: until the interrupt sets esi)
// 12: 85 F6              test esi, esi
// 14: 74 FB              jz 0x11
// 16: 64 A1 10 00 00 00  mov eax, fs:[0x10]    (fs base = BASE + 0x100: 0xCAFEF00D)
// 1C: F4                 hlt
static const uint8_t k_code[] = {0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0xA2, 0x89, 0xC3, 0xCD, 0x3F, 0x34, 0x12, 0x31, 0xF6,
                                 0x31, 0xD2, 0x42, 0x85, 0xF6, 0x74, 0xFB, 0x64, 0xA1, 0x10, 0x00, 0x00, 0x00, 0xF4};

static int s_interrupts, s_cpuids, s_ints;

static bool sysop(void*, F86eCpu* cpu, uint32_t kind, uint32_t length) {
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
    void* mem = mmap((void*)(uintptr_t)BASE, 0x10000, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (mem != (void*)(uintptr_t)BASE) {
        perror("mmap");
        return 1;
    }
    memcpy(mem, k_code, sizeof(k_code));
    const uint32_t magic = 0xCAFEF00D;
    memcpy((uint8_t*)mem + 0x110, &magic, 4);

    F86eConfig config{};
    config.sysop = sysop;
    config.x87_reduced = 1;
    if (!f86e_init(&config)) {
        fprintf(stderr, "host lacks rv64gv_zba_zbb_zbs\n");
        return 1;
    }
    F86eCpu* cpu = f86e_cpu_create();
    f86e_set_eip(cpu, BASE);
    f86e_set_gpr(cpu, F86E_ESP, BASE + 0x8000);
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
    return ok ? 0 : 1;
}
