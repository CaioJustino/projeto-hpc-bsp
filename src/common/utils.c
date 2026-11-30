#define _POSIX_C_SOURCE 200809L
#include "utils.h"
#include <time.h>



/*
    * Função get_time_sec: Obtém o tempo atual do sistema em segundos com precisão de nanossegundos.

    * Retorna:
        - Tempo monotônico decorrido em segundos (double).
*/
double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
