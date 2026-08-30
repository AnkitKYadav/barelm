#include "mmap_loader.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

int mmap_open(const char *path, MmapBuffer *buf) {
    buf->file_handle = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                                   OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (buf->file_handle == INVALID_HANDLE_VALUE) return -1;

    LARGE_INTEGER size;
    if (!GetFileSizeEx(buf->file_handle, &size)) {
        CloseHandle(buf->file_handle);
        return -1;
    }
    buf->size = (size_t)size.QuadPart;

    buf->map_handle = CreateFileMappingA(buf->file_handle, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!buf->map_handle) {
        CloseHandle(buf->file_handle);
        return -1;
    }

    buf->data = MapViewOfFile(buf->map_handle, FILE_MAP_READ, 0, 0, 0);
    if (!buf->data) {
        CloseHandle(buf->map_handle);
        CloseHandle(buf->file_handle);
        return -1;
    }
    return 0;
}

void mmap_close(MmapBuffer *buf) {
    if (buf->data) UnmapViewOfFile(buf->data);
    if (buf->map_handle) CloseHandle(buf->map_handle);
    if (buf->file_handle) CloseHandle(buf->file_handle);
}

#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

int mmap_open(const char *path, MmapBuffer *buf) {
    buf->fd = open(path, O_RDONLY);
    if (buf->fd < 0) return -1;

    struct stat sb;
    if (fstat(buf->fd, &sb) == -1) {
        close(buf->fd);
        return -1;
    }
    buf->size = (size_t)sb.st_size;

    buf->data = mmap(NULL, buf->size, PROT_READ, MAP_SHARED, buf->fd, 0);
    if (buf->data == MAP_FAILED) {
        close(buf->fd);
        return -1;
    }

#if defined(MADV_WILLNEED)
    madvise(buf->data, buf->size, MADV_WILLNEED);
#endif
    return 0;
}

void mmap_close(MmapBuffer *buf) {
    if (buf->data && buf->data != MAP_FAILED) {
        munmap(buf->data, buf->size);
    }
    if (buf->fd >= 0) {
        close(buf->fd);
    }
}
#endif