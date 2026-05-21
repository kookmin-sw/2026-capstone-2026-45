import { useQuery } from "@tanstack/react-query";
import { z } from "zod";
import { axiosInstance } from "#root/constant.ts";

export const StockEntry = z.object({
	ticker: z.string(),
	name: z.string(),
});

export const StockListResponse = z.object({
	stocks: z.array(StockEntry),
});

export const useQueryStockList = () =>
	useQuery({
		queryKey: ["useQueryStockList"],
		queryFn: async () => {
			const result = await axiosInstance.get("/stocks");
			const data = await StockListResponse.parseAsync(result.data);
			return data.stocks;
		},
	});
