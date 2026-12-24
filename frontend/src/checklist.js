export const setItemCompleted = (application, itemId, completed) => {
  const items = application.checklist.items.map((item) => (
    item.item_id === itemId ? { ...item, status: completed ? 'completed' : 'pending' } : item
  ));
  return {
    ...application,
    update_error: null,
    checklist: {
      ...application.checklist,
      items,
      completed_count: items.filter((item) => item.can_complete && item.status === 'completed').length,
    },
  };
};

export const latestChecklistIndex = (messages) => (
  messages.findLastIndex((message) => Boolean(message.application?.checklist))
);
