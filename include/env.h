#ifndef ENV_H
#define ENV_H

typedef enum {
    ENV_SELECTION_VALID,
    ENV_SELECTION_INVALID
} EnvSelectionStatus;

/* Lê METHOD e resolve MATRIX ou o par MATRIX_PATH/RHS_PATH. */
EnvSelectionStatus read_env_selection(int *method_id, const char **matrix_path, const char **rhs_path);

/* Zero seleciona a execução por tolerância, e -1 indica valor inválido. */
int read_env_fixed_iterations(void);

#endif
