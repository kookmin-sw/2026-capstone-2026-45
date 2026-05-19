import { useQuery } from "@tanstack/react-query";
import { z } from "zod";
import { axiosInstance } from "#root/constant.ts";

export const ChatMessageEntry = z.object({
	message_id: z.int32(),
	depth: z.int32(),
	content: z.string(),
	is_markdown: z.boolean(),
	extra_content: z.string().nullish(),
});

export const ChatDetailResponse = z.object({
	display_name: z.string(),
	is_completed: z.boolean(),
	hwp_file_id: z.string().uuid().nullish(),
	pdf_file_id: z.string().uuid().nullish(),
	progress: z.number().nullish(),
	template_id: z.int32(),
	source_docs: z.array(z.int32()),
	messages: z.array(ChatMessageEntry),
	status: z.number().int(),
});

export type ChatMessageEntry = z.infer<typeof ChatMessageEntry>;

export const useQueryChatDetail = (chatId: number, enabled = true) =>
	useQuery({
		queryKey: ["useQueryChatDetail", chatId],
		queryFn: async () => {
			const result = await axiosInstance.get(`/chats/${chatId}`);
			const data = await ChatDetailResponse.parseAsync(result.data);
			return data;
		},
		enabled,
		refetchInterval: 5000,
	});
