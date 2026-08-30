#ifndef MMAP_LOADER_H
#define MMAP_LOADER_H

#include <stddef.h>

typedef struct {
    void *data;
    size_t size;
#ifdef _WIN32
    void *file_handle;
    void *map_handle;
#else
    int fd;
#endif
} MmapBuffer;

int mmap_open(const char *path, MmapBuffer *buf);
void mmap_close(MmapBuffer *buf);

#endif // MMAP_LOADER_H