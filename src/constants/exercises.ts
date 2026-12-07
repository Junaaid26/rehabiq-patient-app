import { ExerciseDefinition } from '../types';

/**
 * Fixed 8-exercise supported clinical library for the RehabIQ patient app:
 * 1. Shoulder Abduction (MobiPhysio E01)
 * 2. Shoulder External Rotation (MobiPhysio E03)
 * 3. Shoulder Circumduction (MobiPhysio E05)
 * 5. Hip Flexion (MobiPhysio E07)
 * 6. Leg Abduction (REHAB24-6 Ex4)
 * 7. Squat (REHAB24-6 Ex6)
 * 9. Forward Lunge (REHAB24-6 Ex5)
 * 10. Lumbar Flexion (MobiPhysio E08)
 */
export const SUPPORTED_EXERCISE_IDS = [1, 2, 3, 5, 6, 7, 9, 10] as const;
export const EXCLUDED_EXERCISE_IDS = [4, 8, 11, 12] as const;

export function isSupportedExerciseId(exerciseId: number): boolean {
  return (SUPPORTED_EXERCISE_IDS as readonly number[]).includes(exerciseId);
}

export const SUPPORTED_EXERCISES: ExerciseDefinition[] = [
  {
    exercise_id: 1,
    name: 'Shoulder Abduction',
    name_ur: 'کندھے کو سائیڈ سے اوپر اٹھانا (شولڈر ایبڈکشن)',
    target_area: 'Shoulder and upper body',
    typical_context:
      'Frozen shoulder (adhesive capsulitis); shoulder stiffness; reduced shoulder range of motion',
    candidate_dataset: 'MobiPhysio [7] — exercise video.',
    capture_view: 'Frontal',
    recommended_camera_setup: 'Frontal; keep both shoulders, elbows and wrists visible.',
    recommended_camera_setup_ur: 'سامنے کا منظر؛ دونوں کندھے، کہنیاں اور کلائیاں کیمرے میں واضح رکھیں۔',
    required_joints: [
      'left_shoulder',
      'right_shoulder',
      'left_elbow',
      'right_elbow',
      'left_wrist',
      'right_wrist',
    ],
    default_target_range: 90,
    default_sets: 3,
    default_reps: 12,
    primary_angle_joints: ['left_hip', 'left_shoulder', 'left_elbow'],
    rest_threshold_deg: 25,
    instructions_en: 'Stand upright facing the camera and raise your arm sideways to shoulder height.',
    instructions_ur: 'کیمرے کے سامنے سیدھے کھڑے ہوں اور بازو کو سائیڈ سے کندھے کی اونچائی تک اٹھائیں۔',
  },
  {
    exercise_id: 2,
    name: 'Shoulder External Rotation',
    name_ur: 'کندھے کی بیرونی گردش (شولڈر ایکسٹرنل روٹیشن)',
    target_area: 'Shoulder and upper body',
    typical_context:
      'Rotator cuff disorders; shoulder stiffness; reduced external rotation',
    candidate_dataset: 'MobiPhysio [7] — exercise video.',
    capture_view: 'Frontal or slight oblique',
    recommended_camera_setup:
      'Frontal or slight oblique; keep upper arms and forearms visible.',
    recommended_camera_setup_ur:
      'سامنے یا ہلکا ترچھا منظر؛ بازو کے اوپری اور نچلے حصے واضح رکھیں۔',
    required_joints: [
      'left_shoulder',
      'right_shoulder',
      'left_elbow',
      'right_elbow',
      'left_wrist',
      'right_wrist',
    ],
    default_target_range: 60,
    default_sets: 3,
    default_reps: 10,
    primary_angle_joints: ['left_shoulder', 'left_elbow', 'left_wrist'],
    rest_threshold_deg: 20,
    instructions_en: 'Keep your elbow bent at 90 degrees close to your side and rotate your forearm outward.',
    instructions_ur: 'کہنی کو 90 درجے پر موڑ کر جسم کے قریب رکھیں اور کلائی کو باہر کی طرف گھمائیں۔',
  },
  {
    exercise_id: 3,
    name: 'Shoulder Circumduction',
    name_ur: 'کندھے کی گول حرکت (شولڈر سرکمڈکشن)',
    target_area: 'Shoulder and upper body',
    typical_context:
      'Frozen shoulder; shoulder stiffness; restricted shoulder movement',
    candidate_dataset: 'MobiPhysio [7] — exercise video.',
    capture_view: 'Frontal',
    recommended_camera_setup:
      'Frontal; frame head to waist with both arms unobstructed.',
    recommended_camera_setup_ur:
      'سامنے کا منظر؛ سر سے کمر تک جسم اور دونوں بازو بغیر کسی رکاوٹ کے فریم میں رکھیں۔',
    required_joints: [
      'nose',
      'left_shoulder',
      'right_shoulder',
      'left_elbow',
      'right_elbow',
      'left_wrist',
      'right_wrist',
      'left_hip',
      'right_hip',
    ],
    default_target_range: 110,
    default_sets: 2,
    default_reps: 10,
    primary_angle_joints: ['left_hip', 'left_shoulder', 'left_wrist'],
    rest_threshold_deg: 30,
    instructions_en: 'Perform controlled circular shoulder motions keeping both arms unobstructed.',
    instructions_ur: 'دونوں بازو واضح رکھتے ہوئے کندھے کو آہستہ اور متوازن گول دائرے میں گھمائیں۔',
  },
  {
    exercise_id: 5,
    name: 'Hip Flexion',
    name_ur: 'کولہے کو آگے موڑنا (ہپ فلیکشن)',
    target_area: 'Hip and lower limb',
    typical_context:
      'Hip osteoarthritis; hip stiffness; restricted hip movement',
    candidate_dataset: 'MobiPhysio [7] — exercise video.',
    capture_view: 'Side',
    recommended_camera_setup: 'Side view; include trunk, hip, knee and foot.',
    recommended_camera_setup_ur: 'سائیڈ کا منظر؛ دھڑ، کولہا، گھٹنا اور پاؤں فریم میں واضح رکھیں۔',
    required_joints: ['left_shoulder', 'left_hip', 'left_knee', 'left_ankle'],
    default_target_range: 85,
    default_sets: 3,
    default_reps: 12,
    primary_angle_joints: ['left_shoulder', 'left_hip', 'left_knee'],
    rest_threshold_deg: 160,
    instructions_en: 'Stand in side view and lift your knee forward toward your chest with a steady trunk.',
    instructions_ur: 'کیمرے کے سائیڈ رخ کھڑے ہوں اور دھڑ سیدھا رکھتے ہوئے گھٹنے کو آگے اٹھائیں۔',
  },
  {
    exercise_id: 6,
    name: 'Leg Abduction',
    name_ur: 'کھڑے ہو کر ٹانگ سائیڈ میں اٹھائیں',
    clinical_alias: 'Standing hip abduction',
    clinical_alias_ur: 'کھڑے ہو کر ٹانگ سائیڈ میں اٹھائیں',
    target_area: 'Hip and lower limb',
    typical_context:
      'Hip abductor weakness; hip osteoarthritis; reduced pelvic stability',
    candidate_dataset: 'REHAB24-6 [6] — exercise video.',
    capture_view: 'Frontal',
    recommended_camera_setup: 'Frontal; include pelvis and both legs/feet.',
    recommended_camera_setup_ur: 'سامنے کا منظر؛ کولہے اور دونوں ٹانگیں/پاؤں فریم میں رکھیں۔',
    required_joints: [
      'left_hip',
      'right_hip',
      'left_knee',
      'right_knee',
      'left_ankle',
      'right_ankle',
    ],
    default_target_range: 50,
    default_sets: 3,
    default_reps: 12,
    primary_angle_joints: ['right_hip', 'left_hip', 'left_ankle'],
    rest_threshold_deg: 15,
    instructions_en: 'Stand tall and lift your leg out to the side while keeping your knee straight and pelvis level.',
    instructions_ur: 'کھڑے ہو کر ٹانگ سائیڈ میں اٹھائیں اور اپنا گھٹنا سیدھا رکھیں۔',
  },
  {
    exercise_id: 7,
    name: 'Squat',
    name_ur: 'اسکواٹ (گھٹنے موڑ کر بیٹھنا)',
    target_area: 'Hip and lower limb',
    typical_context:
      'Knee osteoarthritis; lower-limb weakness; functional mobility limitations',
    candidate_dataset: 'REHAB24-6 [6] — exercise video.',
    capture_view: 'Side or front-oblique',
    recommended_camera_setup:
      'Side or front-oblique; keep head, hips, knees and feet in frame.',
    recommended_camera_setup_ur:
      'سائیڈ یا ترچھا منظر؛ سر، کولہے، گھٹنے اور پاؤں مکمل فریم میں رکھیں۔',
    required_joints: [
      'nose',
      'left_hip',
      'right_hip',
      'left_knee',
      'right_knee',
      'left_ankle',
      'right_ankle',
    ],
    default_target_range: 90,
    default_sets: 3,
    default_reps: 10,
    primary_angle_joints: ['left_hip', 'left_knee', 'left_ankle'],
    rest_threshold_deg: 165,
    instructions_en: 'Lower your hips slowly as if sitting into a chair while keeping knees aligned over toes.',
    instructions_ur: 'گھٹنوں کو پنجوں کی سیدھ میں رکھتے ہوئے آہستہ سے کرسی پر بیٹھنے کے انداز میں نیچے جائیں۔',
  },
  {
    exercise_id: 9,
    name: 'Forward Lunge',
    name_ur: 'فارورڈ لنج (آگے قدم بڑھا کر گھٹنا موڑنا)',
    target_area: 'Hip and lower limb',
    typical_context:
      'Knee or hip osteoarthritis; lower-limb weakness; impaired functional movement',
    candidate_dataset: 'ExeCheck [21]',
    capture_view: 'Side or front-oblique',
    recommended_camera_setup:
      'Side or front-oblique; full body and both feet visible.',
    recommended_camera_setup_ur:
      'سائیڈ یا ترچھا منظر؛ پورا جسم اور دونوں پاؤں کیمرے میں واضح رکھیں۔',
    required_joints: [
      'nose',
      'left_shoulder',
      'right_shoulder',
      'left_hip',
      'right_hip',
      'left_knee',
      'right_knee',
      'left_ankle',
      'right_ankle',
    ],
    default_target_range: 95,
    default_sets: 3,
    default_reps: 10,
    primary_angle_joints: ['left_hip', 'left_knee', 'left_ankle'],
    rest_threshold_deg: 165,
    instructions_en: 'Step forward with one leg and lower your hips until the front knee is controlled.',
    instructions_ur: 'ایک پاؤں آگے بڑھائیں اور دھڑ کو سیدھا رکھتے ہوئے گھٹنے کو متوازن حد تک موڑیں۔',
  },
  {
    exercise_id: 10,
    name: 'Lumbar Flexion',
    name_ur: 'کمر کا آگے جھکاؤ (لمبر فلیکشن)',
    target_area: 'Back and trunk',
    typical_context:
      'Nonspecific low back pain; lumbar stiffness; reduced trunk flexion',
    candidate_dataset: 'MobiPhysio [7] — exercise video.',
    capture_view: 'Side',
    recommended_camera_setup: 'Side view; include shoulders, hips and pelvis.',
    recommended_camera_setup_ur: 'سائیڈ کا منظر؛ کندھے، کولہے اور کمر واضح رکھیں۔',
    required_joints: ['left_shoulder', 'left_hip', 'left_knee'],
    default_target_range: 60,
    default_sets: 2,
    default_reps: 10,
    primary_angle_joints: ['left_shoulder', 'left_hip', 'left_knee'],
    rest_threshold_deg: 165,
    instructions_en: 'Stand in side view and gently bend your trunk forward within a pain-free range.',
    instructions_ur: 'سائیڈ رخ کھڑے ہو کر بغیر درد کی حد میں کمر کو آہستہ آگے جھکائیں۔',
  },
];

/** Backwards-compatible alias referencing the exact 8 supported exercises. */
export const FIXED_12_EXERCISES: ExerciseDefinition[] = SUPPORTED_EXERCISES;
