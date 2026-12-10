#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

enum { ALIGN = 16384, MAX_PIECES = 16 };
static const char *plan_name = "raon.expert_read_plan";

typedef struct {
    int fd, view;
    off_t start, file_size;
    Py_ssize_t size, dest;
} Piece;

typedef struct {
    int pieces, views;  /* file pieces of one expert; destination views (largest view index + 1) */
    Piece items[MAX_PIECES];
} Plan;

static void release_plan(PyObject *capsule) {
    free(PyCapsule_GetPointer(capsule, plan_name));
}

static PyObject *plan(PyObject *self, PyObject *args) {
    PyObject *rows;
    if (!PyArg_ParseTuple(args, "O!", &PyList_Type, &rows)) return NULL;
    Py_ssize_t n = PyList_GET_SIZE(rows);
    if (n < 1 || n > MAX_PIECES) {
        PyErr_SetString(PyExc_ValueError, "an expert must have 1 to 16 file pieces");
        return NULL;
    }
    Plan *plan = calloc(1, sizeof(*plan));
    if (!plan) return PyErr_NoMemory();
    plan->pieces = (int)n;
    for (int i = 0; i < n; ++i) {
        int fd, view;
        long long offset, file_size;
        Py_ssize_t count, dest;
        if (!PyArg_ParseTuple(PyList_GET_ITEM(rows, i), "iLLnin",
                              &fd, &offset, &file_size, &count, &view, &dest)) {
            free(plan);
            return NULL;
        }
        if (fd < 0 || offset < 0 || file_size <= offset || count <= 0 ||
            view < 0 || view >= MAX_PIECES || dest < 0) {
            free(plan);
            PyErr_SetString(PyExc_ValueError, "invalid expert file piece");
            return NULL;
        }
        plan->items[i] = (Piece){fd, view, offset, file_size, count, dest};
        if (view + 1 > plan->views) plan->views = view + 1;
    }
    PyObject *out = PyCapsule_New(plan, plan_name, release_plan);
    if (!out) free(plan);
    return out;
}

static PyObject *read_expert(PyObject *self, PyObject *args) {
    PyObject *capsule, *views, *staging;
    Py_ssize_t expert;
    if (!PyArg_ParseTuple(args, "OnO!O", &capsule, &expert, &PyList_Type, &views, &staging))
        return NULL;
    const Plan *plan = PyCapsule_GetPointer(capsule, plan_name);
    if (!plan) return NULL;
    const Piece *items = plan->items;
    const int pieces = plan->pieces, nviews = plan->views;
    if (PyList_GET_SIZE(views) != nviews || expert < 0) {
        PyErr_SetString(PyExc_ValueError, "invalid expert destinations");
        return NULL;
    }

    Py_buffer buffers[MAX_PIECES] = {{0}}, raw = {0};
    PyObject *result = NULL;
    if (PyObject_GetBuffer(staging, &raw, PyBUF_WRITABLE) < 0) goto cleanup;
    if ((uintptr_t)raw.buf % ALIGN) {
        PyErr_SetString(PyExc_ValueError, "staging buffer is not aligned");
        goto cleanup;
    }
    for (int i = 0; i < nviews; ++i)
        if (PyObject_GetBuffer(PyList_GET_ITEM(views, i), &buffers[i], PyBUF_WRITABLE) < 0) goto cleanup;

    off_t first[MAX_PIECES], skip[MAX_PIECES];
    size_t bytes[MAX_PIECES];
    for (int i = 0; i < pieces; ++i) {
        const Piece *p = &items[i];
        if (expert >= (p->file_size - p->start) / p->size ||
            p->size > buffers[p->view].len - p->dest) {
            PyErr_SetString(PyExc_ValueError, "expert file or destination range is invalid");
            goto cleanup;
        }
        off_t off = p->start + expert * p->size;
        first[i] = off / ALIGN * ALIGN;
        skip[i] = off - first[i];
        off_t end = off + p->size;
        off_t padding = (ALIGN - end % ALIGN) % ALIGN;
        end += padding < p->file_size - end ? padding : p->file_size - end;
        bytes[i] = end - first[i];
        if (bytes[i] > (size_t)raw.len) {
            PyErr_SetString(PyExc_ValueError, "expert staging buffer is too small");
            goto cleanup;
        }
    }
    int error = 0, short_piece = -1;
    ssize_t received = 0;
    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < pieces; ++i) {
        const Piece *p = &items[i];
        do {
            received = pread(p->fd, raw.buf, bytes[i], first[i]);
        } while (received < 0 && errno == EINTR);
        if (received < 0) {
            error = errno;
            break;
        }
        if ((size_t)received != bytes[i]) {
            short_piece = i;
            break;
        }
        memcpy((char *)buffers[p->view].buf + p->dest, (const char *)raw.buf + skip[i], p->size);
    }
    Py_END_ALLOW_THREADS
    if (error) {
        errno = error;
        PyErr_SetFromErrno(PyExc_OSError);
    } else if (short_piece >= 0) {
        PyErr_Format(PyExc_OSError, "short read at %lld: %zd of %zu bytes",
                     (long long)first[short_piece], received, bytes[short_piece]);
    } else {
        result = Py_NewRef(Py_None);
    }
cleanup:
    for (int i = 0; i < MAX_PIECES; ++i) if (buffers[i].obj) PyBuffer_Release(&buffers[i]);
    if (raw.obj) PyBuffer_Release(&raw);
    return result;
}

static PyMethodDef methods[] = {
    {"plan", plan, METH_VARARGS, NULL},
    {"read_expert", read_expert, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL},
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_expert_readloop", NULL, -1, methods};
PyMODINIT_FUNC PyInit__expert_readloop(void) { return PyModule_Create(&module); }
