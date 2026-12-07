import { AppNotification } from '../../types';
import { apiClient } from '../api/apiClient';

export class NotificationService {
  public async fetchPatientNotifications(): Promise<AppNotification[]> {
    try {
      return await apiClient.request<AppNotification[]>('/patients/me/notifications', {
        method: 'GET',
      });
    } catch {
      return [];
    }
  }

  public async markAsRead(notificationId: string): Promise<AppNotification | null> {
    try {
      return await apiClient.request<AppNotification>(
        `/patients/me/notifications/${notificationId}/read`,
        {
          method: 'PATCH',
        },
      );
    } catch {
      return null;
    }
  }

  public async markAllAsRead(): Promise<void> {
    try {
      await apiClient.request<{ marked_read: number }>(
        '/patients/me/notifications/read-all',
        {
          method: 'POST',
        },
      );
    } catch {
      // ignore transient error
    }
  }
}

export const notificationService = new NotificationService();
