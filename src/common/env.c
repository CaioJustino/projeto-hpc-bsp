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
    const char *custom_matrix = getenv("MATRIX_PATH");
    const char *custom_rhs = getenv("RHS_PATH");

    if (!method) {
        fprintf(stderr, "Erro: defina METHOD no ambiente.\n");
        return ENV_SELECTION_INVALID;
    }
    int id = parse_id(method, INT_MAX);
    if (id < 0) {
        fprintf(stderr, "Erro: METHOD='%s' inválido. Informe um ID numérico.\n", method);
        return ENV_SELECTION_INVALID;
    }

    if (custom_matrix || custom_rhs) {
        if (matrix || !custom_matrix || !*custom_matrix || !custom_rhs || !*custom_rhs) {
            fprintf(stderr, "Erro: use MATRIX ou o par MATRIX_PATH e RHS_PATH.\n");
            return ENV_SELECTION_INVALID;
        }
        *method_id = id;
        *matrix_path = custom_matrix;
        *rhs_path = custom_rhs;
        return ENV_SELECTION_VALID;
    }
    if (!matrix) {
        fprintf(stderr, "Erro: defina MATRIX ou o par MATRIX_PATH e RHS_PATH.\n");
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

int read_env_fixed_iterations(void) {
    const char *value = getenv("FIXED_ITERATIONS");
    if (!value) {
        return 0;
    }
    int count = parse_id(value, INT_MAX);
    if (count <= 0) {
        fprintf(stderr, "Erro: FIXED_ITERATIONS deve ser um inteiro positivo.\n");
        return -1;
    }
    return count;
}
