from tumour_gene import additional_patients


if __name__ == "__main__":
    plan = additional_patients(300, 40, "c", "one_missing")
    print(f"Without the existing patients: {plan['N_req']} fully measured patients.")
    print(f"With 40 existing patients: {plan['n_M']} (range {plan['n_range']}).")
