# Niveau de la Romanche par vision

Mesurer le niveau de la Romanche à Livet (Isère) à partir des photos d'une caméra fixe, prises toutes les
15 minutes.

## En direct (en pause)

> **Caméra rangée pour l'hiver.** Elle a été retirée de la berge le 14/12/2026 : la dernière mesure date du
> 13/12/2026 à 16h30, et c'est elle qui est affichée ci-dessous. Le direct reprendra quand la caméra sera
> remise en place au printemps.

<p align="center">
  <img src=".github/direct_hiver/niveau_5j.png" alt="Hauteur d'eau mesurée par les 3 modèles du 9 au 13 décembre 2026" width="720">
</p>

<p align="center">
  <img src=".github/direct_hiver/niveau_live.jpg" alt="Dernière photo de la caméra avant l'hiver (13/12/2026 16h30) et niveau d'eau mesuré" width="720">
</p>

- **trait vert** : DINOv2
- **trait bleu** : SAM affiné
- **trait rouge** : SAM sans entraînement
- **pointillés blancs** : repères 1,0 / 1,5 / 1,8 m

Mise à jour automatique arrêtée · [historique jusqu'au 13/12](.github/direct_hiver/historique.csv) · pour la reprise : réactiver le workflow [Niveau en direct](https://github.com/MathisBorie/vision_romanche_level/actions/workflows/niveau_live.yml) et remettre les liens des images vers la branche `live`

## Trois modèles disponibles

Trois modèles sont disponibles, avec leurs poids, dans [`niveau_eau/`](niveau_eau/).
**[Télécharger le dossier](https://github.com/MathisBorie/vision_romanche_level/releases/download/modeles-v1/niveau_eau.zip)** : la fonction et un [notebook d'exemple](niveau_eau/exemple.ipynb)
(photos de l'API, mesure, graphe des 5 derniers jours).

```python
from niveau_eau import mesurer_niveau
mesurer_niveau("photo.jpg", methode=3)   # 1 SAM brut, 2 SAM affiné, 3 DINOv2
```

On en garde trois parce qu'ils ne vieilliront pas pareil. DINOv2 et SAM affiné ont appris sur nos photos :
si la berge change (végétation, crue, neige), ils peuvent se dérégler. **SAM sans entraînement est le moins
précis sur le papier, mais sans doute le plus stable** : il sépare juste l'eau du reste, sans dépendre de
l'aspect de la berge.

## Résultats

Erreur sur 883 photos de 3 semaines jamais vues à l'entraînement (juin, septembre, octobre), en pixels.
Vers 1 m d'eau, 1 px ≈ 1 cm.

| Famille | Méthode | Erreur moyenne | Médiane | Pire cas | À 10 px près | À 20 px près |
|---|---|---|---|---|---|---|
| Sans apprentissage | Lignes de pixels (texture) | 20,6 | 9,0 | 255 | 58 % | 81 % |
| Études mathématiques | PLS + réseau | 10,7 | 9,3 | 105 | 53 % | 88 % |
| | POD + réseau | 10,5 | 8,8 | 121 | 55 % | 90 % |
| Apprentissage | CNN entraîné de zéro | 7,7 | 6,5 | 30 | 68 % | 97 % |
| | **SAM sans entraînement** | 8,9 | 7,0 | 574 | 71 % | 95 % |
| | **SAM affiné** | 6,5 | 6,0 | 28 | 78 % | 99,4 % |
| | ResNet-50 affiné | 6,3 | 5,3 | 23 | 78 % | 99,4 % |
| | **DINOv2 gelé + tête** | **5,9** | **5,2** | **23** | **83 %** | **99,9 %** |
| Référence | toujours le niveau moyen | 47,4 | | | | |

## Organisation

| Dossier | Contenu |
|---|---|
| [`niveau_eau/`](niveau_eau/) | les 3 modèles prêts à l'emploi (poids dans la [Release](https://github.com/MathisBorie/vision_romanche_level/releases/tag/modeles-v1)) |
| [`etudes/`](etudes/) | approches mathématiques : POD, Fourier, PLS, produits scalaires, lignes de pixels, statistiques d'erreur |
| [`apprentissage/`](apprentissage/) | réseaux entraînés : encodeurs (DINOv2, ConvNeXt, ResNet), SAM, CNN, comparaison de toutes les méthodes |
| [`donnees/`](donnees/) | photos, annotation manuelle du niveau, découpage train / test |
| [`rapport/`](rapport/) | rapport et diapositives |

Mathis Borie, Aymen Bouakkaz, Tristan Lymburner.
