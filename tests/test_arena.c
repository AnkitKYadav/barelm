#include "arena.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

int main(void) {
    uint8_t memory[1024];
    MemoryArena arena;
    arena_init(&arena, memory, sizeof(memory));

    // Test 64-byte alignment
    void *ptr1 = arena_alloc(&arena, 13, 64);
    assert(ptr1 != NULL);
    assert(((uintptr_t)ptr1 % 64) == 0);

    void *ptr2 = arena_alloc(&arena, 27, 64);
    assert(ptr2 != NULL);
    assert(((uintptr_t)ptr2 % 64) == 0);
    assert((uint8_t *)ptr2 >= (uint8_t *)ptr1 + 64);

    // Test out-of-memory bounds
    void *ptr_overflow = arena_alloc(&arena, 2048, 8);
    assert(ptr_overflow == NULL);

    arena_reset(&arena);
    assert(arena.offset == 0);

    printf("[PASS] Memory arena tests passed.\n");
    return 0;
}