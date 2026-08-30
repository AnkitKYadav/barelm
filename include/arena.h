#ifndef ARENA_H
#define ARENA_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    uint8_t *buffer;
    size_t capacity;
    size_t offset;
} MemoryArena;

void arena_init(MemoryArena *arena, void *backing_buffer, size_t capacity);
void* arena_alloc(MemoryArena *arena, size_t size, size_t alignment);
void arena_reset(MemoryArena *arena);

#endif // ARENA_H