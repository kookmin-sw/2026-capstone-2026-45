import { notifications } from "@mantine/notifications";
import { QueryCache, QueryClient } from "@tanstack/react-query";
import axios from "axios";
import type { Template } from "./types";

export const TEMPLATES: Template[] = [
	{
		id: 1,
		name: "보고서 템플릿 1",
		description: "양식",
		thumbnail: "/api/images/template/template_1.png",
	},
];

export const queryClient = new QueryClient({
	queryCache: new QueryCache({
		onError: (error, query) => {
			const key = JSON.stringify(query.queryKey);
			console.error(`Query error on ${key}:\n`, error);
		},
	}),
});

export const axiosInstance = axios.create({
	baseURL: "/api",
});

export const ChatStatus = {
	CREATED: 0,
	EXTRACTING_COMPANY_INFO: 10,
	AWAITING_USER_INPUT_COMPANY: 20,
	GENERATING_REPORT: 30,
	COMPLETED: 100,
	FAILED: 999,
} as const;

export type ChatStatus = (typeof ChatStatus)[keyof typeof ChatStatus];

axiosInstance.interceptors.response.use(
	(response) => response,
	(error) => {
		notifications.show({
			title: "오류",
			message: "네트워크/서버 오류가 발생했습니다",
			color: "red",
		});
		return Promise.reject(error);
	},
);
