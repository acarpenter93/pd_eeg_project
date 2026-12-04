# Dataset discovery for data\raw\ds007526

- README.md: present
- README: MISSING
- dataset_description.json: present
- participants.tsv: present
- participants.json: present

## participants.tsv
columns: participant_id, subject_id, group, updrs_part_iii, updrs_total, moca, age, sex, disease_duration, ledd, pigd_score, td_score, ctt
```
  participant_id subject_id group  updrs_part_iii  updrs_total  moca   age sex  disease_duration  ledd  pigd_score  td_score    ctt
0        sub-001     HC0001    HC             0.0          0.0  30.0  42.0   M               NaN   NaN         NaN       NaN    NaN
1        sub-002     HC0003    HC             2.0          3.0  27.0  60.0   M               NaN   NaN         NaN       NaN   66.0
2        sub-003     HC0004    HC             0.0          1.0  27.0  60.0   F               NaN   NaN         NaN       NaN   63.0
3        sub-004     HC0005    HC             1.0          1.0  25.0  72.0   M               NaN   NaN         NaN       NaN  116.0
4        sub-005     HC0006    HC             NaN          NaN   NaN  47.0   M               NaN   NaN         NaN       NaN    NaN
```

## sourcedata\clinical_data\full_UPDRS_data.tsv
columns: Subject, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 1.10, 1.11, 1.12, 1.13, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 2.9, 2.10, 2.11, 2.12, 2.13, 3.1, 3.2, 3.3a, 3.3b, 3.3c, 3.3d, 3.3e, 3.4a, 3.4b, 3.5a, 3.5b, 3.6a, 3.6b, 3.7a, 3.7b, 3.8a, 3.8b, 3.9, 3.10, 3.11, 3.12, 3.13, 3.14, 3.15a, 3.15b, 3.16a, 3.16b, 3.17a, 3.17b, 3.17c, 3.17d, 3.17e, 3.18, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6
```
  Subject  1.1  1.2  1.3  1.4  1.5  1.6  1.7  1.8  1.9  1.10  1.11  1.12  1.13  2.1  2.2  2.3  2.4  2.5  2.6  2.7  2.8  2.9  2.10  2.11  2.12  2.13  3.1  3.2  3.3a  3.3b  3.3c  3.3d  3.3e  3.4a  3.4b  3.5a  3.5b  3.6a  3.6b  3.7a  3.7b  3.8a  3.8b  3.9  3.10  3.11  3.12  3.13  3.14  3.15a  3.15b  3.16a  3.16b  3.17a  3.17b  3.17c  3.17d  3.17e  3.18  4.1  4.2  4.3  4.4  4.5  4.6
0  PDM001  1.0  0.0  1.0  1.0  2.0  0.0  2.0  3.0  0.0   2.0   1.0   1.0   3.0  0.0  0.0  0.0  1.0  1.0  1.0  2.0  2.0  2.0   2.0   1.0   2.0   1.0  1.0  2.0   2.0   2.0   2.0   0.0   0.0   2.0   3.0   1.0   2.0   1.0   2.0   2.0   3.0   2.0   3.0  0.0   1.0   0.0   2.0   1.0   2.0    1.0    1.0    1.0    1.0    0.0    0.0    0.0    0.0    0.0   0.0  0.0  0.0  0.0  0.0  0.0  0.0
1  PDM002  1.0  0.0  0.0  1.0  0.0  0.0  2.0  0.0  0.0   1.0   1.0   0.0   0.0  0.0  0.0  0.0  0.0  1.0  0.0  0.0  0.0  1.0   1.0   0.0   0.0   0.0  0.0  1.0   0.0   2.0   2.0   2.0   3.0   1.0   2.0   1.0   0.0   0.0   0.0   0.0   2.0   0.0   1.0  0.0   0.0   0.0   0.0   0.0   0.0    0.0    1.0    0.0    0.0    0.0    1.0    0.0    0.0    0.0   1.0  0.0  0.0  0.0  0.0  0.0  0.0
2  PDM003  0.0  0.0  1.0  1.0  1.0  0.0  1.0  0.0  1.0   2.0   0.0   0.0   2.0  1.0  1.0  1.0  1.0  1.0  1.0  0.0  1.0  2.0   2.0   1.0   1.0   0.0  0.0  1.0   1.0   0.0   1.0   1.0   0.0   1.0   1.0   1.0   1.0   0.0   0.0   0.0   0.0   1.0   1.0  0.0   1.0   0.0   0.0   1.0   1.0    0.0    0.0    0.0    0.0    1.0    0.0    3.0    2.0    0.0   3.0  0.0  0.0  2.0  2.0  1.0  0.0
3  PDM004  0.0  0.0  0.0  0.0  0.0  0.0  1.0  1.0  0.0   1.0   0.0   0.0   0.0  0.0  0.0  0.0  0.0  0.0  0.0  1.0  0.0  0.0   2.0   0.0   0.0   0.0  0.0  2.0   1.0   2.0   1.0   1.0   1.0   3.0   2.0   1.0   1.0   2.0   2.0   3.0   2.0   2.0   2.0  0.0   1.0   0.0   0.0   2.0   2.0    3.0    0.0    2.0    0.0    3.0    2.0    0.0    0.0    0.0   4.0  0.0  0.0  1.0  1.0  1.0  0.0
4  PDM005  1.0  2.0  0.0  0.0  0.0  0.0  0.0  2.0  2.0   0.0   1.0   3.0   3.0  1.0  3.0  0.0  0.0  2.0  0.0  1.0  0.0  0.0   0.0   3.0   1.0   1.0  1.0  1.0   1.0   0.0   0.0   2.0   1.0   2.0   2.0   2.0   2.0   1.0   1.0   3.0   3.0   2.0   1.0  3.0   2.0   1.0   4.0   3.0   3.0    0.0    0.0    0.0    0.0    0.0    0.0    0.0    0.0    0.0   0.0  1.0  1.0  0.0  0.0  0.0  0.0
```

## sourcedata\clinical_data\longitudinal_clinical_data.tsv
columns: subject_id, eeg_date, followup_date, updrs_total, updrs_part_iii, moca, ledd
```
  subject_id    eeg_date followup_date  updrs_total  updrs_part_iii  moca    ledd
0     PD0027  2019-11-25    2025-07-21           44              20    23   400.0
1     PD0023  2019-09-12    2024-04-24           34              20    30     0.0
2     PD0031  2020-01-23    2024-03-14           47              31    29   300.0
3     PDM007  2021-03-03    2025-03-24           70              36    18  1200.0
4     PDM001  2020-12-28    2024-12-04           47              17    27   300.0
```

## data dictionary participants.json
```
{
    "participant_id": {
        "Description": "Unique participant identifier"
    },
    "subject_id": {
        "Description": "Unique original subject identifier"
    },
    "group": {
        "Description": "Group assignment of the participant",
        "Levels": {
            "HC": "Healthy Control",
            "PD": "Parkinson's Disease"
        }
    },
    "updrs_part_iii": {
        "Description": "Motor Disorders Society Unified Parkinson's Disease Rating Scale, part III (motor examination)"
    },
    "updrs_total": {
        "Description": "Motor Disorders Society Unified Parkinson's Disease Rating Scale, total score"
    },
    "moca": {
        "Description": "Montreal Cognitive Assessment score, a measure of cognitive function"
    },
    "age": {
        "Description": "Age of the participant at time of testing",
        "Units": "years"
    },
    "sex": {
        "Description": "Biological sex of the participant",
        "Levels": {
            "F": "female",
            "M": "male"
        }
    },
    "disease_duration": {
        "Description": "Time passed since the participant was diagnosed with Parkinson's disease",
        "Units": "months"
    },
    "ledd": {
        "Description": "Levodopa Equivalent Daily Dose, a standardized measure of the total daily dose of anti-parkinsonian medications",
        "Units": "mg"
    },
    "pigd_score": {
        "Description": "Postural Instability and Gait Difficulty score, calculated from specific items in the MDS-UPDRS"
    },
    "td_score": {
        "Description": "Tremor Dominant score, calculated from specific items in the MDS-UPDRS"
    },
    "ctt": {
        "Description": "Color Trails Test time duration, a measure of executive function and processing speed."
    }
}

```

## Recordings matching task 'rest': 116
- data\raw\ds007526\sub-029\eeg\sub-029_task-rest_eeg.set
- data\raw\ds007526\sub-030\eeg\sub-030_task-rest_eeg.set
- data\raw\ds007526\sub-031\eeg\sub-031_task-rest_eeg.set
- data\raw\ds007526\sub-032\eeg\sub-032_task-rest_eeg.set
- data\raw\ds007526\sub-033\eeg\sub-033_task-rest_eeg.set
- data\raw\ds007526\sub-034\eeg\sub-034_task-rest_eeg.set
- data\raw\ds007526\sub-035\eeg\sub-035_task-rest_eeg.set
- data\raw\ds007526\sub-036\eeg\sub-036_task-rest_eeg.set
- data\raw\ds007526\sub-037\eeg\sub-037_task-rest_eeg.set
- data\raw\ds007526\sub-038\eeg\sub-038_task-rest_eeg.set