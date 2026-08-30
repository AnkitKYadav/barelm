#include "arena.h"
#include <assert.h>

void arena_init(MemoryArena *arena, void *backing_buffer, size_t capacity) {
    arena->buffer = (uint8_t *)backing_buffer;
    arena->capacity = capacity;
    arena->offset = 0;
}

void* arena_alloc(MemoryArena *arena, size_t size, size_t alignment) {
    uintptr_t current_ptr = (uintptr_t)(arena->buffer + arena->offset);
    uintptr_t aligned_ptr = (current_ptr + (alignment - 1)) & ~(uintptr_t)(alignment - 1);
    size_t padding = aligned_ptr - current_ptr;

    if (arena->offset + padding + size > arena->capacity) {
        return NULL; // Out of memory
    }

    arena->offset += padding + size;
    return (void *)aligned_ptr;
}

void arena_reset(MemoryArena *arena) {
    arena->offset = 0;
}