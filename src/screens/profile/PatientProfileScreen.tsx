import React, { useEffect, useRef, useState } from 'react';
import {
  Alert,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { BilingualHeader } from '../../components/common/BilingualHeader';
import { SIX_TEMPORAL_MODELS } from '../../constants/pose';
import { useAppContext } from '../../context/AppContext';
import { TEMPORAL_MODEL_ONNX_FILENAMES } from '../../services/inference/temporalModelService';
import { azureSpeechService } from '../../services/speech/azureSpeechService';
import { RehabIQTheme } from '../../theme';

export interface PatientProfileScreenProps {
  onBack: () => void;
  scrollOffsetY?: number;
}

export const PatientProfileScreen: React.FC<PatientProfileScreenProps> = ({
  onBack,
  scrollOffsetY,
}) => {
  const scrollRef = useRef<ScrollView | null>(null);

  useEffect(() => {
    if (typeof scrollOffsetY === 'number') {
      const timer = setTimeout(() => {
        scrollRef.current?.scrollTo({ y: scrollOffsetY, animated: false });
      }, 120);
      return () => clearTimeout(timer);
    }
  }, [scrollOffsetY]);
  const {
    patient,
    language,
    setLanguage,
    isRTL,
    strings,
    poseSource,
    setPoseSource,
    selectedTemporalModel,
    setSelectedTemporalModel,
    voiceGuidanceEnabled,
    setVoiceGuidanceEnabled,
    updatePatientProfile,
    updatePatientCredentials,
    logout,
  } = useAppContext();

  const isUr = language === 'ur';
  const [azureKey, setAzureKey] = useState<string>('');
  const [azureRegion, setAzureRegion] = useState<string>('eastus');
  const [phoneInput, setPhoneInput] = useState<string>(patient?.phone_number ?? '');
  const [goalsInput, setGoalsInput] = useState<string>(
    patient?.rehabilitation_goals ?? '',
  );
  const [profileSavedMsg, setProfileSavedMsg] = useState<string | null>(null);

  // Account Security (Email & Password change)
  const [currentPassword, setCurrentPassword] = useState<string>('');
  const [newEmail, setNewEmail] = useState<string>('');
  const [confirmEmail, setConfirmEmail] = useState<string>('');
  const [newPassword, setNewPassword] = useState<string>('');
  const [confirmPassword, setConfirmPassword] = useState<string>('');
  const [securityStatus, setSecurityStatus] = useState<{
    type: 'success' | 'error';
    text: string;
  } | null>(null);
  const [updatingSecurity, setUpdatingSecurity] = useState<boolean>(false);

  const performCredentialsUpdate = async () => {
    setUpdatingSecurity(true);
    setSecurityStatus(null);
    try {
      const payload: {
        current_password: string;
        new_email?: string;
        new_password?: string;
        confirm_password?: string;
      } = {
        current_password: currentPassword,
      };
      if (newEmail.trim()) {
        payload.new_email = newEmail.trim().toLowerCase();
      }
      if (newPassword) {
        payload.new_password = newPassword;
        payload.confirm_password = confirmPassword;
      }
      const res = await updatePatientCredentials(payload);
      setCurrentPassword('');
      setNewEmail('');
      setConfirmEmail('');
      setNewPassword('');
      setConfirmPassword('');
      const updatedLabel = res.updated_fields.join(' & ');
      setSecurityStatus({
        type: 'success',
        text: isUr
          ? 'آپ کے اکاؤنٹ کی معلومات کامیابی سے اپ ڈیٹ ہو گئیں۔'
          : `Successfully updated your ${updatedLabel || 'account credentials'}.`,
      });
    } catch (err) {
      setSecurityStatus({
        type: 'error',
        text:
          err instanceof Error
            ? err.message
            : 'Unable to update email or password.',
      });
    } finally {
      setUpdatingSecurity(false);
    }
  };

  const handleRequestCredentialsUpdate = () => {
    setSecurityStatus(null);
    const trimmedEmail = newEmail.trim().toLowerCase();
    const trimmedConfirmEmail = confirmEmail.trim().toLowerCase();

    if (!currentPassword) {
      setSecurityStatus({
        type: 'error',
        text: isUr
          ? 'تبدیلی کی تصدیق کے لیے موجودہ پاس ورڈ درج کریں۔'
          : 'Enter your current password to confirm account changes.',
      });
      return;
    }
    if (!trimmedEmail && !newPassword) {
      setSecurityStatus({
        type: 'error',
        text: isUr
          ? 'نیا ای میل یا نیا پاس ورڈ درج کریں۔'
          : 'Enter a new email address and/or a new password to update.',
      });
      return;
    }
    if (trimmedEmail) {
      const emailOk = /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(trimmedEmail);
      if (!emailOk) {
        setSecurityStatus({
          type: 'error',
          text: isUr
            ? 'براہ کرم درست ای میل ایڈریس درج کریں۔'
            : 'Please enter a valid email address.',
        });
        return;
      }
      if (trimmedEmail !== trimmedConfirmEmail) {
        setSecurityStatus({
          type: 'error',
          text: isUr
            ? 'نیا ای میل اور تصدیقی ای میل مطابقت نہیں رکھتے۔'
            : 'New email and confirmation email do not match.',
        });
        return;
      }
    }
    if (newPassword) {
      const strongEnough =
        newPassword.length >= 8 &&
        /[A-Za-z]/.test(newPassword) &&
        /\d/.test(newPassword);
      if (!strongEnough) {
        setSecurityStatus({
          type: 'error',
          text: isUr
            ? 'نیا پاس ورڈ کم از کم 8 حروف کا ہو اور اس میں حروف اور اعداد دونوں شامل ہوں۔'
            : 'New password must be at least 8 characters and include both letters and numbers.',
        });
        return;
      }
      if (newPassword !== confirmPassword) {
        setSecurityStatus({
          type: 'error',
          text: isUr
            ? 'نیا پاس ورڈ اور تصدیقی پاس ورڈ مطابقت نہیں رکھتے۔'
            : 'New password and confirmation do not match.',
        });
        return;
      }
    }

    const summaryParts: string[] = [];
    if (trimmedEmail) summaryParts.push(`email to ${trimmedEmail}`);
    if (newPassword) summaryParts.push('password');

    if (Alert && typeof Alert.alert === 'function') {
      Alert.alert(
        isUr ? 'اکاؤنٹ کی تبدیلی کی تصدیق کریں' : 'Confirm Account Update',
        isUr
          ? 'کیا آپ واقعی اپنے اکاؤنٹ کا ای میل/پاس ورڈ تبدیل کرنا چاہتے ہیں؟'
          : `Are you sure you want to update your ${summaryParts.join(' and ')}?`,
        [
          { text: isUr ? 'منسوخ کریں' : 'Cancel', style: 'cancel' },
          {
            text: isUr ? 'تصدیق کریں' : 'Confirm',
            onPress: () => void performCredentialsUpdate(),
          },
        ],
      );
    } else {
      void performCredentialsUpdate();
    }
  };

  useEffect(() => {
    setPhoneInput(patient?.phone_number ?? '');
    setGoalsInput(patient?.rehabilitation_goals ?? '');
  }, [patient?.phone_number, patient?.rehabilitation_goals]);

  const handleSavePatientDetails = async () => {
    try {
      await updatePatientProfile({
        phone_number: phoneInput,
        rehabilitation_goals: goalsInput,
      });
      setProfileSavedMsg(
        isUr ? 'پروفائل محفوظ کر لی گئی۔' : 'Profile saved to backend.',
      );
      setTimeout(() => setProfileSavedMsg(null), 3000);
    } catch (err) {
      setProfileSavedMsg(
        err instanceof Error ? err.message : 'Unable to save profile.',
      );
    }
  };

  const handleSaveAzureConfig = () => {
    azureSpeechService.configure({
      subscriptionKey: azureKey,
      region: azureRegion,
      enabled: voiceGuidanceEnabled,
    });
  };

  return (
    <View style={styles.safeArea}>
      <BilingualHeader
        titleEn={strings.profile.screenTitle}
        titleUr="مریض پروفائل اور ترتیبات"
        onBack={onBack}
      />

      <ScrollView
        ref={scrollRef}
        style={styles.scrollView}
        contentContainerStyle={[
          styles.container,
          isRTL && styles.rtlContainer,
        ]}
        scrollEnabled={true}
        bounces={true}
        alwaysBounceVertical={true}
        showsVerticalScrollIndicator={true}
        nestedScrollEnabled={true}
        directionalLockEnabled={true}
        keyboardShouldPersistTaps="handled">
        {/* Patient Account Info */}
        <View style={styles.card}>
          <Text style={[styles.sectionTitle, isUr && styles.textRight]}>
            {strings.profile.patientAccountTitle}
          </Text>
          <Text style={[styles.valuePrimary, isUr && styles.textRight]}>
            {isUr
              ? (patient?.full_name_ur ?? patient?.full_name ?? '—')
              : (patient?.full_name ?? '—')}
          </Text>
          <Text style={[styles.valueSub, isUr && styles.textRight]}>
            {patient?.email ?? '—'}
          </Text>
          {patient?.condition ? (
            <Text style={[styles.valueSub, isUr && styles.textRight]}>
              {isUr ? 'تشخیص' : 'Condition'}: {patient.condition}
            </Text>
          ) : null}
          {patient?.therapist ? (
            <Text style={[styles.valueMeta, isUr && styles.textRight]}>
              {strings.profile.assignedTherapistLabel}:{' '}
              {patient.therapist.full_name} ({patient.therapist.organization})
            </Text>
          ) : null}

          <TextInput
            style={styles.input}
            value={phoneInput}
            onChangeText={setPhoneInput}
            placeholder={isUr ? 'فون نمبر' : 'Phone number'}
            placeholderTextColor={RehabIQTheme.colors.textMuted}
          />
          <TextInput
            style={styles.input}
            value={goalsInput}
            onChangeText={setGoalsInput}
            placeholder={
              isUr ? 'بحالی کے اہداف' : 'Rehabilitation goals'
            }
            placeholderTextColor={RehabIQTheme.colors.textMuted}
          />
          <TouchableOpacity
            style={styles.applyBtn}
            onPress={() => void handleSavePatientDetails()}>
            <Text style={styles.applyBtnText}>
              {strings.profile.saveButton}
            </Text>
          </TouchableOpacity>
          {profileSavedMsg ? (
            <Text style={[styles.metaHint, isUr && styles.textRight]}>
              {profileSavedMsg}
            </Text>
          ) : null}
        </View>

        {/* Account Security: Change Email & Password */}
        <View style={styles.card}>
          <Text style={[styles.sectionTitle, isUr && styles.textRight]}>
            {isUr ? 'اکاؤنٹ سیکیورٹی (ای میل اور پاس ورڈ)' : 'Account Security (Email & Password)'}
          </Text>
          <Text style={[styles.metaHint, isUr && styles.textRight]}>
            {isUr
              ? 'اپنا ای میل یا پاس ورڈ تبدیل کرنے کے لیے موجودہ پاس ورڈ کی تصدیق ضروری ہے۔'
              : 'Verify your current password to update your sign-in email or password.'}
          </Text>

          <TextInput
            testID="security-current-password-input"
            style={styles.input}
            value={currentPassword}
            onChangeText={setCurrentPassword}
            secureTextEntry={true}
            autoCapitalize="none"
            placeholder={isUr ? 'موجودہ پاس ورڈ (لازمی)' : 'Current password (required)'}
            placeholderTextColor={RehabIQTheme.colors.textMuted}
          />
          <TextInput
            testID="security-new-email-input"
            style={styles.input}
            value={newEmail}
            onChangeText={setNewEmail}
            keyboardType="email-address"
            autoCapitalize="none"
            placeholder={isUr ? 'نیا ای میل ایڈریس (اختیاری)' : 'New email address (optional)'}
            placeholderTextColor={RehabIQTheme.colors.textMuted}
          />
          {newEmail.trim().length > 0 ? (
            <TextInput
              testID="security-confirm-email-input"
              style={styles.input}
              value={confirmEmail}
              onChangeText={setConfirmEmail}
              keyboardType="email-address"
              autoCapitalize="none"
              placeholder={isUr ? 'نئے ای میل کی تصدیق کریں' : 'Confirm new email address'}
              placeholderTextColor={RehabIQTheme.colors.textMuted}
            />
          ) : null}
          <TextInput
            testID="security-new-password-input"
            style={styles.input}
            value={newPassword}
            onChangeText={setNewPassword}
            secureTextEntry={true}
            autoCapitalize="none"
            placeholder={
              isUr
                ? 'نیا پاس ورڈ (کم از کم 8 حروف، حروف + اعداد)'
                : 'New password (min 8 chars, letters & numbers)'
            }
            placeholderTextColor={RehabIQTheme.colors.textMuted}
          />
          {newPassword.length > 0 ? (
            <TextInput
              testID="security-confirm-password-input"
              style={styles.input}
              value={confirmPassword}
              onChangeText={setConfirmPassword}
              secureTextEntry={true}
              autoCapitalize="none"
              placeholder={isUr ? 'نئے پاس ورڈ کی تصدیق کریں' : 'Confirm new password'}
              placeholderTextColor={RehabIQTheme.colors.textMuted}
            />
          ) : null}

          <TouchableOpacity
            testID="security-update-btn"
            style={[styles.applyBtn, updatingSecurity && { opacity: 0.6 }]}
            disabled={updatingSecurity}
            onPress={handleRequestCredentialsUpdate}>
            <Text style={styles.applyBtnText}>
              {updatingSecurity
                ? isUr
                  ? 'محفوظ کیا جا رہا ہے...'
                  : 'Updating...'
                : isUr
                  ? 'ای میل / پاس ورڈ اپ ڈیٹ کریں'
                  : 'Update Email / Password'}
            </Text>
          </TouchableOpacity>

          {securityStatus ? (
            <Text
              style={[
                styles.metaHint,
                isUr && styles.textRight,
                {
                  color:
                    securityStatus.type === 'error'
                      ? RehabIQTheme.colors.danger
                      : RehabIQTheme.colors.primary,
                  fontWeight: '600',
                },
              ]}>
              {securityStatus.text}
            </Text>
          ) : null}
        </View>

        {/* Language Selection (English LTR vs Urdu RTL) */}
        <View style={styles.card}>
          <Text style={[styles.sectionTitle, isUr && styles.textRight]}>
            {strings.profile.languageSectionTitle}
          </Text>
          <View
            style={[
              styles.optionRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <TouchableOpacity
              style={[
                styles.langOptionBtn,
                language === 'en' && styles.langOptionBtnActive,
              ]}
              onPress={() => void setLanguage('en')}>
              <Text
                style={[
                  styles.langOptionText,
                  language === 'en' && styles.langOptionTextActive,
                ]}>
                {strings.profile.englishOption}
              </Text>
            </TouchableOpacity>

            <TouchableOpacity
              style={[
                styles.langOptionBtn,
                language === 'ur' && styles.langOptionBtnActive,
              ]}
              onPress={() => void setLanguage('ur')}>
              <Text
                style={[
                  styles.langOptionText,
                  language === 'ur' && styles.langOptionTextActive,
                ]}>
                {strings.profile.urduOption}
              </Text>
            </TouchableOpacity>
          </View>
        </View>

        {/* Azure AI Speech Voice Guidance Settings */}
        <View style={styles.card}>
          <Text style={[styles.sectionTitle, isUr && styles.textRight]}>
            {strings.profile.voiceSettingsTitle}
          </Text>
          <View
            style={[
              styles.switchRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <Text style={[styles.switchLabel, isUr && styles.textRight]}>
              {strings.profile.voiceEnabledLabel}
            </Text>
            <Switch
              value={voiceGuidanceEnabled}
              onValueChange={setVoiceGuidanceEnabled}
              trackColor={{
                false: '#D1D5DB',
                true: RehabIQTheme.colors.primary,
              }}
            />
          </View>
          <Text style={[styles.metaHint, isUr && styles.textRight]}>
            Active Voice:{' '}
            {azureSpeechService.getVoiceNameForLanguage(language)}
          </Text>
          <TextInput
            style={styles.input}
            value={azureKey}
            onChangeText={setAzureKey}
            placeholder="Optional Azure Speech Subscription Key"
            placeholderTextColor={RehabIQTheme.colors.textMuted}
            secureTextEntry
          />
          <View
            style={[
              styles.inlineRow,
              isRTL ? styles.rowReverse : styles.rowNormal,
            ]}>
            <TextInput
              style={[styles.input, styles.flexOne]}
              value={azureRegion}
              onChangeText={setAzureRegion}
              placeholder="Azure Region (e.g. eastus)"
            />
            <TouchableOpacity
              style={styles.applyBtn}
              onPress={handleSaveAzureConfig}>
              <Text style={styles.applyBtnText}>
                {strings.profile.saveButton}
              </Text>
            </TouchableOpacity>
          </View>
        </View>

        {/* Pose Estimation & Six Temporal Models Configuration */}
        <View style={styles.card}>
          <Text style={[styles.sectionTitle, isUr && styles.textRight]}>
            {strings.profile.poseSettingsTitle}
          </Text>
          <Text style={[styles.subLabel, isUr && styles.textRight]}>
            Pose Estimation Source (Common 17-Joint Mapping)
          </Text>
          <View style={styles.optionRow}>
            <TouchableOpacity
              style={[
                styles.langOptionBtn,
                poseSource === 'MediaPipe' && styles.langOptionBtnActive,
              ]}
              onPress={() => setPoseSource('MediaPipe')}>
              <Text
                style={[
                  styles.langOptionText,
                  poseSource === 'MediaPipe' && styles.langOptionTextActive,
                ]}>
                MediaPipe (Primary)
              </Text>
            </TouchableOpacity>
            <TouchableOpacity
              style={[
                styles.langOptionBtn,
                poseSource === 'YOLO26n-Pose' && styles.langOptionBtnActive,
              ]}
              onPress={() => setPoseSource('YOLO26n-Pose')}>
              <Text
                style={[
                  styles.langOptionText,
                  poseSource === 'YOLO26n-Pose' && styles.langOptionTextActive,
                ]}>
                YOLO26n-Pose (Fallback)
              </Text>
            </TouchableOpacity>
          </View>

          <Text
            style={[
              styles.subLabel,
              styles.marginTopMd,
              isUr && styles.textRight,
            ]}>
            Candidate Temporal Sequence Model (OBJ-02 / FR-02)
          </Text>
          <View style={styles.modelsGrid}>
            {SIX_TEMPORAL_MODELS.map(modelName => {
              const isSelected = selectedTemporalModel === modelName;
              return (
                <TouchableOpacity
                  key={modelName}
                  style={[
                    styles.modelChip,
                    isSelected && styles.modelChipActive,
                  ]}
                  onPress={() => setSelectedTemporalModel(modelName)}>
                  <Text
                    style={[
                      styles.modelChipText,
                      isSelected && styles.modelChipTextActive,
                    ]}>
                    {modelName}
                  </Text>
                </TouchableOpacity>
              );
            })}
          </View>
          <Text style={styles.metaHint}>
            Expected ONNX Weight File:{' '}
            {TEMPORAL_MODEL_ONNX_FILENAMES[selectedTemporalModel]}
          </Text>
        </View>

        <TouchableOpacity style={styles.signOutBtn} onPress={logout}>
          <Text style={styles.signOutText}>
            {strings.profile.signOutButton}
          </Text>
        </TouchableOpacity>
      </ScrollView>
    </View>
  );
};

const styles = StyleSheet.create({
  safeArea: {
    flex: 1,
    minHeight: 0,
    backgroundColor: RehabIQTheme.colors.background,
  },
  scrollView: {
    flex: 1,
  },
  container: {
    flexGrow: 1,
    paddingHorizontal: RehabIQTheme.spacing.xl,
    paddingBottom: 48,
  },
  rtlContainer: {},
  rowNormal: {
    flexDirection: 'row',
  },
  rowReverse: {
    flexDirection: 'row-reverse',
  },
  textRight: {
    textAlign: 'right',
    writingDirection: 'rtl',
  },
  card: {
    backgroundColor: RehabIQTheme.colors.surface,
    borderRadius: RehabIQTheme.borderRadius.xl,
    padding: RehabIQTheme.spacing.lg,
    marginBottom: RehabIQTheme.spacing.md,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.borderSubtle,
    ...RehabIQTheme.shadows.card,
  },
  sectionTitle: {
    fontSize: 15,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
    marginBottom: RehabIQTheme.spacing.sm,
  },
  valuePrimary: {
    fontSize: 18,
    fontWeight: '700',
    color: RehabIQTheme.colors.textPrimary,
  },
  valueSub: {
    fontSize: 13,
    color: RehabIQTheme.colors.textSecondary,
    marginTop: 2,
  },
  valueMeta: {
    fontSize: 12,
    color: RehabIQTheme.colors.primary,
    marginTop: 6,
    fontWeight: '600',
  },
  optionRow: {
    flexDirection: 'row',
    gap: 10,
    marginTop: 6,
  },
  langOptionBtn: {
    flex: 1,
    paddingVertical: 12,
    paddingHorizontal: 10,
    borderRadius: RehabIQTheme.borderRadius.md,
    backgroundColor: RehabIQTheme.colors.background,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.border,
  },
  langOptionBtnActive: {
    backgroundColor: RehabIQTheme.colors.primary,
    borderColor: RehabIQTheme.colors.primary,
  },
  langOptionText: {
    fontSize: 13,
    fontWeight: '600',
    color: RehabIQTheme.colors.textPrimary,
  },
  langOptionTextActive: {
    color: '#FFFFFF',
  },
  switchRow: {
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 8,
  },
  switchLabel: {
    fontSize: 13,
    color: RehabIQTheme.colors.textPrimary,
    fontWeight: '600',
    flex: 1,
  },
  metaHint: {
    fontSize: 11,
    color: RehabIQTheme.colors.textMuted,
    marginTop: 6,
    marginBottom: 8,
  },
  input: {
    backgroundColor: RehabIQTheme.colors.background,
    borderRadius: RehabIQTheme.borderRadius.sm,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 12,
    color: RehabIQTheme.colors.textPrimary,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.border,
    marginTop: 6,
  },
  inlineRow: {
    alignItems: 'center',
    gap: 8,
  },
  flexOne: {
    flex: 1,
  },
  applyBtn: {
    backgroundColor: RehabIQTheme.colors.primary,
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: RehabIQTheme.borderRadius.sm,
    marginTop: 6,
  },
  applyBtnText: {
    color: '#FFFFFF',
    fontSize: 12,
    fontWeight: '700',
  },
  subLabel: {
    fontSize: 12,
    fontWeight: '600',
    color: RehabIQTheme.colors.textSecondary,
  },
  marginTopMd: {
    marginTop: RehabIQTheme.spacing.md,
  },
  modelsGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    marginTop: 8,
  },
  modelChip: {
    paddingHorizontal: 13,
    paddingVertical: 8,
    borderRadius: RehabIQTheme.borderRadius.pill,
    backgroundColor: RehabIQTheme.colors.background,
    borderWidth: 1,
    borderColor: RehabIQTheme.colors.border,
  },
  modelChipActive: {
    backgroundColor: RehabIQTheme.colors.primary,
    borderColor: RehabIQTheme.colors.primary,
  },
  modelChipText: {
    fontSize: 12,
    fontWeight: '600',
    color: RehabIQTheme.colors.textPrimary,
  },
  modelChipTextActive: {
    color: '#FFFFFF',
  },
  signOutBtn: {
    backgroundColor: RehabIQTheme.colors.dangerBg,
    borderRadius: RehabIQTheme.borderRadius.lg,
    paddingVertical: 15,
    alignItems: 'center',
    marginTop: RehabIQTheme.spacing.sm,
  },
  signOutText: {
    color: RehabIQTheme.colors.danger,
    fontSize: 14,
    fontWeight: '700',
  },
});
