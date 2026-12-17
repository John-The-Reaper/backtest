# Ancienne copie de data_manager

La copie intégrée à backtest a été déplacée ici le 13 octobre 2026 pour éviter
qu'elle masque le paquet principal `../../data_manager`.

Les neuf fichiers source sont conservés à l'identique, y compris les changements
locaux non commités. `data_manager-sha256.json` contient leurs empreintes au moment
du déplacement. Cette archive est exclue des packages installés et ne doit pas
être ajoutée à `PYTHONPATH`.

Les corrections locales de CCXT auto et du nom de source du cache ont été
reportées dans le paquet principal avec tests de non-régression. Les nouvelles
modifications de providers appartiennent à ce paquet principal.
