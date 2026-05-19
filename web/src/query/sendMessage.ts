import { useMutation, useQueryClient } from "@tanstack/react-query";
import { axiosInstance } from "#root/constant.ts";

export const useMutationSendMessage = (chatId: number) => {
	const queryClient = useQueryClient();

	return useMutation({
		mutationFn: async (query: string) => {
			await axiosInstance.post(`/chats/${chatId}/query`, { query });
		},
		onSuccess: () => {
			queryClient.invalidateQueries({
				queryKey: ["useQueryChatDetail", chatId],
			});
		},
	});
};
