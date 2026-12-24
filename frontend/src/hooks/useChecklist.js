import { useState } from 'react';
import { setItemCompleted } from '../checklist.js';

export const useChecklist = ({ conversationId, locale, t, fetchWithSession, setMessages, setNotice }) => {
  const [isSavingItem, setIsSavingItem] = useState(false);

  const toggleChecklistItem = async (message, item) => {
    const completed = item.status !== 'completed';
    const showApplication = (application) => setMessages(prev => prev.map(
      (current) => (current.id === message.id ? { ...current, application } : current),
    ));
    const undo = (reason) => {
      showApplication(message.application);
      setNotice(reason);
    };

    setNotice('');
    setIsSavingItem(true);
    showApplication(setItemCompleted(message.application, item.item_id, completed));
    try {
      const response = await fetchWithSession(`/conversations/${conversationId}/checklist`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ item_id: item.item_id, completed, locale }),
        signal: AbortSignal.timeout(15_000),
      });
      if (response.status === 409) {
        undo(t.busy);
      } else if (!response.ok) {
        undo(response.status === 429 ? t.tooFast : t.checklistFailed);
      } else {
        const { application } = await response.json();
        if (!application?.checklist) throw new Error('Checklist response was incomplete');
        showApplication(application);
      }
    } catch {
      undo(t.checklistFailed);
    } finally {
      setIsSavingItem(false);
    }
  };

  return { isSavingItem, toggleChecklistItem };
};
