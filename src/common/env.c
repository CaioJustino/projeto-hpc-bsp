#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include "env.h"

static const struct {
    const char *matrix_path;
    const char *rhs_path;
} matrix_inputs[] = {
    {"data/bcsstk21.mtx", "data/bs/bcsstk21.mtx"},
    {"data/memplus.mtx", "data/bs/memplus.mtx"},
    {"data/add20.mtx", "data/bs/add20.mtx"},
    {"data/thermal2.mtx", "data/bs/thermal2.mtx"}
};

static int parse_id(const char *value, int max_id) {
    if (value[0] < '0' || value[0] > '9') {
        return -1;
    }

    char *end;
    errno = 0;
    long id = strtol(value, &end, 10);
    if (errno == ERANGE || *end != '\0' || id > max_id) {
        return -1;
    }
    return (int)id;
}

EnvSelectionStatus read_env_selection(int *method_id, const char **matrix_path, const char **rhs_path) {
    const char *method = getenv("METHOD");
    const char *matrix = getenv("MATRIX");

    if (!method || !matrix) {
        fprintf(stderr, "Erro: defina METHOD e MATRIX no ambiente.\n");
        return ENV_SELECTION_INVALID;
    }
    int id = parse_id(method, INT_MAX);
    if (id < 0) {
        fprintf(stderr, "Erro: METHOD='%s' inválido. Informe um ID numérico.\n", method);
        return ENV_SELECTION_INVALID;
    }

    const int max_matrix_id = sizeof(matrix_inputs) / sizeof(matrix_inputs[0]) - 1;
    int matrix_id = parse_id(matrix, max_matrix_id);
    if (matrix_id < 0) {
        fprintf(stderr, "Erro: MATRIX='%s' inválida. Use um ID de 0 a %d.\n", matrix, max_matrix_id);
        return ENV_SELECTION_INVALID;
    }

    *method_id = id;
    *matrix_path = matrix_inputs[matrix_id].matrix_path;
    *rhs_path = matrix_inputs[matrix_id].rhs_path;
    return ENV_SELECTION_VALID;
}
