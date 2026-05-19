import { notifications } from "@mantine/notifications";
import { QueryCache, QueryClient } from "@tanstack/react-query";
import axios from "axios";
import type { Template } from "./types";

export const TEMPLATES: Template[] = [
	{
		id: 1,
		name: "보고서 템플릿 1",
		description: "양식",
		thumbnail: "/mock-image.png",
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
