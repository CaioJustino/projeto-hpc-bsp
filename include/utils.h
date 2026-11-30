#ifndef UTILS_H
#define UTILS_H

#ifdef __cplusplus
extern "C" {
#endif

/*
    * Função get_time_sec: Obtém o tempo atual do sistema em segundos com precisão de nanossegundos.

    * Retorna:
        - Tempo monotônico decorrido em segundos (double).
*/
double get_time_sec(void);

#ifdef __cplusplus
}
#endif

#endif /* UTILS_H */
